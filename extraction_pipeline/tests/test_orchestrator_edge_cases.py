"""
Orchestrator edge cases: missing required fields, unusable model replies, and
oversized documents whose merged chunk extraction must pass every validation layer.
"""
from __future__ import annotations

import copy

import pytest

from extraction_pipeline import config
from extraction_pipeline.extraction.engine import ExtractionResponseError
from extraction_pipeline.schemas.validation import FailureMode
from extraction_pipeline.tests.conftest import make_raw_extraction
from extraction_pipeline.validation.json_schema_validator import validate_json_schema
from extraction_pipeline.validation.orchestrator import (
    NonResolvableExtractionError,
    ValidationRetryOrchestrator,
    _merge_extractions,
)


class RecordingEngine:
    """Returns (or raises) each item in turn, recording every call's kwargs."""

    def __init__(self, replies) -> None:
        self._replies = list(replies)
        self.calls: list[dict] = []

    async def extract(self, **kwargs):
        self.calls.append(kwargs)
        reply = self._replies[min(len(self.calls), len(self._replies)) - 1]
        if isinstance(reply, Exception):
            raise reply
        return copy.deepcopy(reply)


OVERSIZED_TEXT = "Line of a long invoice document. " * 1200
assert len(OVERSIZED_TEXT) > config.MAX_TOKENS_PER_CHUNK * 4


# ── Bug 7: missing required fields are tagged and fail fast ─────────────────

def test_json_schema_tags_omitted_required_key_as_missing_field():
    raw = make_raw_extraction()
    del raw["document_type"]

    result = validate_json_schema(raw)

    assert FailureMode.missing_required_field in result.failure_modes


async def test_omitted_required_field_fails_fast_without_retry():
    raw = make_raw_extraction()
    del raw["document_type"]
    engine = RecordingEngine([raw])

    with pytest.raises(NonResolvableExtractionError):
        await ValidationRetryOrchestrator(engine=engine).extract_with_retry("doc-1", "text")

    assert len(engine.calls) == 1


# ── Unusable model reply is retried, not crashed on ──────────────────────────

async def test_malformed_model_reply_is_retried_with_feedback():
    engine = RecordingEngine([
        ExtractionResponseError("Tool call arguments are not valid JSON"),
        make_raw_extraction(document_id="doc-1"),
    ])

    doc, metrics = await ValidationRetryOrchestrator(engine=engine).extract_with_retry(
        "doc-1", "Invoice Total: USD 4,592.50"
    )

    assert doc.invoice_total == 4592.50
    assert metrics.attempt_count == 2
    assert "not valid JSON" in engine.calls[1]["error_feedback"]


# ── Bug 9: chunk merge ───────────────────────────────────────────────────────

def test_merge_moves_currency_with_invoice_total():
    no_total = make_raw_extraction(invoice_total=None, currency=None, total_conf=None)
    with_total = make_raw_extraction(invoice_total=4592.5, currency="USD", total_conf=0.95)

    merged = _merge_extractions([no_total, with_total])

    assert merged["invoice_total"] == 4592.5
    assert merged["currency"] == "USD"


def test_merge_does_not_mutate_chunk_extractions():
    first = make_raw_extraction(invoice_total=None, currency=None, total_conf=None)
    second = make_raw_extraction(invoice_total=10.0, total_conf=0.95)
    before = copy.deepcopy(first)

    _merge_extractions([first, second])

    assert first == before


def test_merge_takes_document_type_from_most_confident_chunk():
    weak = make_raw_extraction(document_type="other", document_type_other_detail="memo",
                               doc_type_conf=0.40)
    strong = make_raw_extraction(document_type="invoice", doc_type_conf=0.97)

    merged = _merge_extractions([weak, strong])

    assert merged["document_type"] == "invoice"
    assert merged["document_type_other_detail"] is None


def test_merge_unions_citations_across_chunks_without_duplicates():
    a = make_raw_extraction(citations=["[1] A", "[2] B"], citations_conf=0.9)
    b = make_raw_extraction(citations=["[2] B", "[3] C"], citations_conf=0.8)

    merged = _merge_extractions([a, b])

    assert merged["citations"] == ["[1] A", "[2] B", "[3] C"]
    assert merged["confidence_scores"]["citations"] == 0.8


async def test_merged_chunks_must_pass_semantic_rules():
    """Every chunk has a non-ISO date: the merge must be rejected and re-extracted."""
    bad = make_raw_extraction(publication_date="March 2024")
    good = make_raw_extraction(publication_date="2024-03-01")
    n_chunks = 2
    engine = RecordingEngine([bad] * n_chunks + [good])

    doc, metrics = await ValidationRetryOrchestrator(engine=engine).extract_with_retry(
        "doc-long", OVERSIZED_TEXT[: config.MAX_TOKENS_PER_CHUNK * 4 + 1000]
    )

    assert doc.publication_date == "2024-03-01"
    assert metrics.attempt_count == 2


async def test_retry_of_oversized_document_never_sends_more_than_one_chunk():
    bad = make_raw_extraction(publication_date="March 2024")
    good = make_raw_extraction(publication_date="2024-03-01")
    engine = RecordingEngine([bad, bad, good])

    await ValidationRetryOrchestrator(engine=engine).extract_with_retry("doc-long", OVERSIZED_TEXT)

    limit = config.MAX_TOKENS_PER_CHUNK * 4
    assert all(len(c["document_text"]) <= limit for c in engine.calls)
    assert any(c.get("error_feedback") for c in engine.calls[1:])
