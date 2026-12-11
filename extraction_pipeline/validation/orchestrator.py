"""
ValidationRetryOrchestrator — the heart of the pipeline.

Flow per document:
  1. Split into chunks if oversized
  2. Loop up to MAX_RETRIES:
       a. Extract (one call, or one call per chunk then merge) → raw_dict
          An unusable model reply counts as a malformed_json failure.
       b. JSON Schema → Pydantic → semantic rule validation
       c. If pass → return ExtractedDocument
       d. Classify failure:
            non_resolvable → raise immediately
            retry_resolvable → feed errors into the next attempt
  3. Raise MaxRetriesExceededError
"""
from __future__ import annotations

import asyncio
import copy
import math
import time
from typing import Optional

from extraction_pipeline import config
from extraction_pipeline.extraction.base import ExtractionResponseError
from extraction_pipeline.extraction.base import Extractor
from extraction_pipeline.extraction.factory import create_engine
from extraction_pipeline.extraction.few_shot import FewShotLibrary
from extraction_pipeline.schemas.extraction import ExtractedDocument
from extraction_pipeline.schemas.validation import (
    ExtractionMetrics,
    FailureMode,
    RetryClassification,
    ValidationResult,
)
from extraction_pipeline.validation.json_schema_validator import validate_json_schema
from extraction_pipeline.validation.pydantic_validator import validate_pydantic
from extraction_pipeline.validation.semantic_rules import validate_semantic


class NonResolvableExtractionError(Exception):
    def __init__(self, document_id: str, result: ValidationResult) -> None:
        self.document_id = document_id
        self.result = result
        super().__init__(
            f"Non-resolvable extraction failure for '{document_id}': "
            + "; ".join(result.error_messages)
        )


class MaxRetriesExceededError(Exception):
    def __init__(self, document_id: str, last_result: ValidationResult) -> None:
        self.document_id = document_id
        self.last_result = last_result
        super().__init__(
            f"Max retries ({config.MAX_RETRIES}) exceeded for '{document_id}'. "
            + "Last errors: " + "; ".join(last_result.error_messages)
        )


def _classify_failure(result: ValidationResult) -> RetryClassification:
    """
    A required key the model omitted is non-resolvable: fail fast rather than retry.
    Everything else (format, type, enum, semantic rule, unusable reply) is retried
    with the error messages as feedback.
    """
    if FailureMode.missing_required_field in result.failure_modes:
        return RetryClassification.non_resolvable
    return RetryClassification.retry_resolvable


def _chunk_text(text: str, max_tokens: int = config.MAX_TOKENS_PER_CHUNK) -> list[str]:
    """Split text into overlapping chunks. Approximates 1 token ≈ 4 chars."""
    max_chars = max_tokens * 4
    overlap = 200  # chars
    if len(text) <= max_chars:
        return [text]
    chunks = []
    start = 0
    while start < len(text):
        end = start + max_chars
        chunks.append(text[start:end])
        start = end - overlap
    return chunks


# Fields that must move together when a later chunk wins, keyed by confidence score.
_MERGE_GROUPS: dict[str, tuple[str, ...]] = {
    "document_type": ("document_type", "document_type_other_detail"),
    "title": ("title",),
    "author": ("author",),
    "publication_date": ("publication_date",),
    "invoice_total": ("invoice_total", "currency"),
}


def _is_score(value) -> bool:
    """A finite number (bools excluded). Raw model output can hold anything."""
    return (
        isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    )


def _as_score(value) -> float:
    """A raw model score as a comparable number; anything unusable counts as 0."""
    return float(value) if _is_score(value) else 0.0


def _merge_extractions(extractions: list[dict]) -> dict:
    """
    Merge chunk extractions. Each field group takes the value from the most confident
    chunk that found it; citations are unioned in order. Inputs are not modified.
    """
    merged = copy.deepcopy(extractions[0])
    if len(extractions) == 1:
        return merged

    if not isinstance(merged.get("confidence_scores"), dict):
        merged["confidence_scores"] = {}  # schema validation reports the missing scores
    scores = merged["confidence_scores"]
    for extraction in extractions[1:]:
        new_scores = extraction.get("confidence_scores")
        if not isinstance(new_scores, dict):
            new_scores = {}

        for score_key, fields in _MERGE_GROUPS.items():
            lead = fields[0]
            if extraction.get(lead) is None:
                continue
            new_conf = _as_score(new_scores.get(score_key))
            current_conf = _as_score(scores.get(score_key))
            if merged.get(lead) is None or new_conf > current_conf:
                for field in fields:
                    merged[field] = copy.deepcopy(extraction.get(field))
                scores[score_key] = new_scores.get(score_key)

        new_citations = extraction.get("citations")
        # Only union real lists: list("a string") would split it into characters.
        if new_citations and isinstance(new_citations, list) and isinstance(
            merged.get("citations") or [], list
        ):
            had_citations = bool(merged.get("citations"))
            combined = list(merged.get("citations") or [])
            for citation in new_citations:
                if citation not in combined:
                    combined.append(citation)
            merged["citations"] = combined
            confs = [new_scores.get("citations")]
            if had_citations:
                confs.append(scores.get("citations"))
            confs = [c for c in confs if _is_score(c)]
            scores["citations"] = min(confs) if confs else None

    overall = compute_overall(scores)
    if overall is not None:
        scores["overall"] = overall

    return merged


def compute_overall(scores: dict) -> Optional[float]:
    """
    The routing score: the minimum of the non-null CRITICAL_FIELDS scores, so a shaky
    non-critical field (say citations) can't drag a clean document into review. Falls
    back to the minimum of all field scores when no critical field was scored. The
    router separately keeps any document with a field below the QA threshold out of
    auto_approve. Returns None when there are no usable field scores at all.

    Also runs on unvalidated chunk output, so anything that isn't a finite number
    (null, a string, a bool, NaN) is ignored rather than allowed to raise.
    """
    if not isinstance(scores, dict):
        return None
    field_scores = {k: float(v) for k, v in scores.items() if k != "overall" and _is_score(v)}
    critical = [v for k, v in field_scores.items() if k in config.CRITICAL_FIELDS]
    pool = critical or list(field_scores.values())
    return min(pool) if pool else None


def validate_extraction(
    raw_dict: dict, attempt: int = 1
) -> tuple[ValidationResult, Optional[ExtractedDocument]]:
    """
    Run the three validation layers in order, stopping at the first failure. On success
    the model's self-reported overall is replaced by compute_overall's.
    """
    result = validate_json_schema(raw_dict, attempt)
    if not result.passed:
        return result, None
    result, doc = validate_pydantic(raw_dict, attempt)
    if not result.passed:
        return result, None
    result = validate_semantic(doc, attempt)
    if not result.passed:
        return result, None
    overall = compute_overall(doc.confidence_scores.model_dump())
    if overall is not None:
        doc.confidence_scores.overall = overall
    return result, doc


class ValidationRetryOrchestrator:
    def __init__(
        self,
        engine: Optional[Extractor] = None,
        few_shot_library: Optional[FewShotLibrary] = None,
    ) -> None:
        self._engine = engine or create_engine()
        self._few_shot = few_shot_library or FewShotLibrary()

    async def extract_with_retry(
        self,
        document_id: str,
        document_text: str,
    ) -> tuple[ExtractedDocument, ExtractionMetrics]:
        start_ms = int(time.time() * 1000)
        metrics = ExtractionMetrics(
            document_id=document_id,
            attempt_count=0,
            validation_failures=0,
            retry_successes=0,
            non_resolvable_failures=0,
            final_status="pending",
        )

        chunks = _chunk_text(document_text)
        few_shot_msgs = self._few_shot.get_examples(document_text[:500])

        error_feedback: Optional[str] = None
        last_result: Optional[ValidationResult] = None

        for attempt in range(1, config.MAX_RETRIES + 1):
            metrics.attempt_count = attempt
            doc: Optional[ExtractedDocument] = None
            try:
                raw_dict = await self._extract(
                    document_id, chunks, few_shot_msgs, error_feedback, attempt
                )
            except ExtractionResponseError as exc:
                result = ValidationResult.failure(
                    modes=[FailureMode.malformed_json],
                    messages=[str(exc)],
                    classification=RetryClassification.retry_resolvable,
                    attempt=attempt,
                )
            else:
                result, doc = validate_extraction(raw_dict, attempt)

            if result.passed and doc is not None:
                if attempt > 1:
                    metrics.retry_successes += 1
                metrics.final_status = "success"
                metrics.processing_time_ms = int(time.time() * 1000) - start_ms
                metrics.retry_count = attempt - 1
                metrics.confidence_distribution = doc.confidence_scores.model_dump()
                return doc, metrics

            metrics.validation_failures += 1
            if _classify_failure(result) == RetryClassification.non_resolvable:
                metrics.non_resolvable_failures += 1
                metrics.final_status = "non_resolvable"
                raise NonResolvableExtractionError(document_id, result)
            error_feedback = "\n".join(result.error_messages)
            last_result = result

        metrics.final_status = "max_retries_exceeded"
        metrics.processing_time_ms = int(time.time() * 1000) - start_ms
        raise MaxRetriesExceededError(document_id, last_result)

    async def _extract(
        self,
        document_id: str,
        chunks: list[str],
        few_shot_msgs: list[dict],
        error_feedback: Optional[str],
        attempt: int,
    ) -> dict:
        """One extraction attempt: a single call, or one call per chunk merged."""
        if len(chunks) == 1:
            raw = await self._engine.extract(
                document_id=document_id,
                document_text=chunks[0],
                few_shot_messages=few_shot_msgs,
                error_feedback=error_feedback,
                attempt_number=attempt,
            )
            raw["document_id"] = document_id  # the caller's id is authoritative
            return raw
        results = await asyncio.gather(
            *(
                self._engine.extract(
                    document_id=f"{document_id}_chunk{i}",
                    document_text=chunk,
                    few_shot_messages=few_shot_msgs,
                    error_feedback=error_feedback,
                    attempt_number=attempt,
                )
                for i, chunk in enumerate(chunks)
            ),
            return_exceptions=True,
        )
        valid = [r for r in results if isinstance(r, dict)]
        if not valid:
            raise next(r for r in results if isinstance(r, BaseException))
        for r in valid:
            r["document_id"] = document_id
        return _merge_extractions(valid)
