"""
ExtractionPipeline — the end-to-end entry point.

    document ─► orchestrator (extract + validate + retry) ─► ConfidenceRouter
             ─► audit log (Postgres) ─► review queue (Redis) for qa_sample / human_review

Batch results take the same route after passing the same validation layers. A
document that never produced a valid extraction, or whose provider call failed
(rate limit, timeout, 5xx), goes to human_review with its errors instead of
raising. Configuration errors (bad key, no access, unknown model) do raise, since
they would fail every document. Documents are always stored under the caller's id. Storage is best-effort: if Postgres or Redis is down,
the result still comes back, with a warning saying what wasn't saved.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

from extraction_pipeline.batch.sla_analyzer import SLAAnalyzer
from extraction_pipeline.routing.confidence_router import ConfidenceRouter
from extraction_pipeline.schemas.batch import BatchJob, BatchResult
from extraction_pipeline.schemas.extraction import ExtractedDocument
from extraction_pipeline.schemas.review import ReviewQueueItem, ReviewRoute
from extraction_pipeline.schemas.validation import ExtractionMetrics
from extraction_pipeline.validation.orchestrator import (
    MaxRetriesExceededError,
    NonResolvableExtractionError,
    ValidationRetryOrchestrator,
    validate_extraction,
)

logger = logging.getLogger(__name__)


def _configuration_errors() -> tuple[type[Exception], ...]:
    """
    Provider errors that would fail every document alike (bad key, no access, unknown
    model). These stop the run instead of sending each document to human review.
    """
    errors: list[type[Exception]] = []
    try:
        import openai
        errors += [openai.AuthenticationError, openai.PermissionDeniedError, openai.NotFoundError]
    except ImportError:
        pass
    try:
        import anthropic
        errors += [anthropic.AuthenticationError, anthropic.PermissionDeniedError,
                   anthropic.NotFoundError]
    except ImportError:
        pass
    return tuple(errors)


_CONFIGURATION_ERRORS = _configuration_errors()


@dataclass
class PipelineResult:
    document_id: str
    route: ReviewRoute
    document: Optional[ExtractedDocument] = None
    metrics: Optional[ExtractionMetrics] = None
    error_messages: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)  # what couldn't be saved

    @property
    def success(self) -> bool:
        return self.document is not None


class ExtractionPipeline:
    def __init__(
        self,
        orchestrator: Optional[ValidationRetryOrchestrator] = None,
        router: Optional[ConfidenceRouter] = None,
        audit_logger=None,
        review_queue=None,
        analytics=None,
    ) -> None:
        self._orchestrator = orchestrator or ValidationRetryOrchestrator()
        self._router = router or ConfidenceRouter()
        if audit_logger is None:
            from extraction_pipeline.storage.audit_log import AuditLogger
            audit_logger = AuditLogger()
        if review_queue is None:
            from extraction_pipeline.review.queue import ReviewQueueManager
            review_queue = ReviewQueueManager()
        if analytics is None:
            from extraction_pipeline.storage.analytics import AnalyticsWriter
            analytics = AnalyticsWriter()
        self._audit = audit_logger
        self._queue = review_queue
        self._analytics = analytics

    # ── Single documents ────────────────────────────────────────────────────

    async def process(self, document_id: str, document_text: str) -> PipelineResult:
        try:
            doc, metrics = await self._orchestrator.extract_with_retry(document_id, document_text)
        except NonResolvableExtractionError as exc:
            return await self._handle_failure(
                document_id, [m.value for m in exc.result.failure_modes],
                exc.result.error_messages, attempt_count=exc.result.attempt_number,
            )
        except MaxRetriesExceededError as exc:
            last = exc.last_result
            return await self._handle_failure(
                document_id,
                [m.value for m in last.failure_modes] if last else [],
                last.error_messages if last else [str(exc)],
                attempt_count=last.attempt_number if last else 0,
            )
        except _CONFIGURATION_ERRORS:
            raise
        except Exception as exc:  # rate limit, timeout, 5xx, connection: this document only
            return await self._handle_failure(
                document_id, ["provider_error"], [f"{type(exc).__name__}: {exc}"],
            )
        return await self._handle_success(doc, metrics)

    # ── Batch results ───────────────────────────────────────────────────────

    async def process_batch_results(
        self, job: BatchJob, recovery_job: Optional[BatchJob] = None
    ) -> list[PipelineResult]:
        """
        Validate, route and persist every document in a finished batch. A recovery
        job's result replaces the primary result for the same custom_id.
        """
        final: dict[str, tuple[BatchResult, str]] = {r.custom_id: (r, job.batch_id) for r in job.results}
        if recovery_job:
            final.update({r.custom_id: (r, recovery_job.batch_id) for r in recovery_job.results})

        results = [await self._process_batch_result(r, batch_id) for r, batch_id in final.values()]

        report = SLAAnalyzer().analyze(job, recovery_job)
        try:
            await self._analytics.write_sla_report(report)
        except Exception as exc:  # storage is best-effort
            logger.warning("SLA report for batch %s not saved: %s", job.batch_id, exc)
        return results

    async def _process_batch_result(self, result: BatchResult, batch_id: str) -> PipelineResult:
        if not result.success or result.extracted_data is None:
            return await self._handle_failure(
                result.document_id, [result.error_type or "batch_request_failed"],
                [result.error_message or "Batch request failed"], batch_id=batch_id,
            )
        # The request's id is authoritative, whatever id the model echoed back.
        extracted = {**result.extracted_data, "document_id": result.document_id}
        validation, doc = validate_extraction(extracted)
        if doc is None:
            return await self._handle_failure(
                result.document_id, [m.value for m in validation.failure_modes],
                validation.error_messages, attempt_count=1, batch_id=batch_id,
            )
        metrics = ExtractionMetrics(
            document_id=doc.document_id, attempt_count=1, validation_failures=0,
            retry_successes=0, non_resolvable_failures=0, final_status="success",
            processing_time_ms=result.latency_ms,
        )
        return await self._handle_success(doc, metrics, batch_id=batch_id)

    # ── Shared persistence ──────────────────────────────────────────────────

    async def _handle_success(
        self, doc: ExtractedDocument, metrics: ExtractionMetrics, batch_id: Optional[str] = None
    ) -> PipelineResult:
        item = self._router.route(doc)
        result = PipelineResult(document_id=doc.document_id, route=item.route,
                                document=doc, metrics=metrics)
        try:
            run_id = await self._audit.log_extraction(doc, metrics, item.route.value, batch_id)
            await self._audit.log_field_scores(doc, run_id)
        except Exception as exc:
            self._warn(result, "audit log", exc)
        await self._enqueue(result, item)
        return result

    async def _handle_failure(
        self,
        document_id: str,
        failure_modes: list[str],
        error_messages: list[str],
        attempt_count: int = 0,
        batch_id: Optional[str] = None,
    ) -> PipelineResult:
        route = ReviewRoute.human_review
        result = PipelineResult(document_id=document_id, route=route, error_messages=error_messages)
        try:
            await self._audit.log_failure(document_id, route.value, failure_modes,
                                          error_messages, attempt_count, batch_id)
        except Exception as exc:
            self._warn(result, "audit log", exc)
        item = ReviewQueueItem(document_id=document_id, route=route, overall_confidence=0.0,
                               error_messages=error_messages)
        await self._enqueue(result, item)
        return result

    async def _enqueue(self, result: PipelineResult, item: ReviewQueueItem) -> None:
        if item.route == ReviewRoute.auto_approve:
            return
        try:
            await self._queue.enqueue(item)
        except Exception as exc:
            self._warn(result, "review queue", exc)

    @staticmethod
    def _warn(result: PipelineResult, target: str, exc: Exception) -> None:
        message = f"{result.document_id}: not written to {target}: {exc}"
        result.warnings.append(message)
        logger.warning(message)
