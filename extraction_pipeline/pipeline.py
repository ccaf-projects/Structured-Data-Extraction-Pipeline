"""
ExtractionPipeline — the end-to-end entry point.

    document ─► orchestrator (extract + validate + retry) ─► ConfidenceRouter
             ─► audit log (Postgres) ─► review queue (Redis) for qa_sample / human_review

Batch results take the same route after passing the same validation layers. A
document that never produced a valid extraction, or whose provider call failed
(rate limit, timeout, 5xx), goes to human_review with its errors instead of
raising. Configuration errors (bad key, no access, unknown model, no credit left) do raise, since
they would fail every document. Documents are always stored under the caller's id.

Storage is best-effort: if Postgres or Redis is down, the result still comes back,
with a warning saying what wasn't saved. A review item is never just dropped: the
Redis write is retried, then parked in Postgres (pending_reviews) and delivered by
redeliver_pending_reviews, which batches and the review API run. `review_delivery`
on the result says which happened. In a batch, one document's unexpected error is
recorded against that document and the rest carry on.
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

from extraction_pipeline import config

from extraction_pipeline.batch.sla_analyzer import SLAAnalyzer
from extraction_pipeline.review.queue import redeliver_pending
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

# An empty balance reaches us as a 429 RateLimitError (OpenAI) or a 402 (Anthropic),
# so it is recognised by its error code rather than its class.
_OUT_OF_CREDIT_CODES = frozenset({"insufficient_quota", "credit_balance_exhausted", "billing_error"})


def _is_configuration_error(exc: Exception) -> bool:
    if isinstance(exc, _CONFIGURATION_ERRORS):
        return True
    codes = {getattr(exc, "code", None), getattr(exc, "type", None)}
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        inner = body.get("error") if isinstance(body.get("error"), dict) else body
        codes |= {inner.get("code"), inner.get("type")}
    return not _OUT_OF_CREDIT_CODES.isdisjoint(codes)


@dataclass
class PipelineResult:
    document_id: str
    route: ReviewRoute
    document: Optional[ExtractedDocument] = None
    metrics: Optional[ExtractionMetrics] = None
    error_messages: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)  # what couldn't be saved
    # not_needed (auto_approve) | queued (in Redis) | pending (parked in Postgres,
    # delivered later) | failed (neither store reachable: needs manual follow-up)
    review_delivery: str = "not_needed"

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
        if not isinstance(document_id, str) or not document_id.strip():
            raise ValueError("document_id must be a non-empty string")
        if not isinstance(document_text, str) or not document_text.strip():
            # Nothing to extract: don't spend a model call, give it to a person.
            return await self._handle_failure(
                document_id, ["empty_document"], ["Document text is empty"],
            )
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
        except Exception as exc:  # rate limit, timeout, 5xx, connection: this document only
            if _is_configuration_error(exc):
                raise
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
        await self.redeliver_pending_reviews()

        final: dict[str, tuple[BatchResult, str]] = {r.custom_id: (r, job.batch_id) for r in job.results}
        if recovery_job:
            final.update({r.custom_id: (r, recovery_job.batch_id) for r in recovery_job.results})

        results = []
        for r, batch_id in final.values():
            try:
                results.append(await self._process_batch_result(r, batch_id))
            except _CONFIGURATION_ERRORS:
                raise
            except Exception as exc:  # this document only; the rest of the batch carries on
                logger.exception("Batch result %s failed unexpectedly", r.document_id)
                results.append(await self._handle_failure(
                    r.document_id, ["internal_error"], [f"{type(exc).__name__}: {exc}"],
                    batch_id=batch_id,
                ))

        try:
            report = SLAAnalyzer().analyze(job, recovery_job)
            await self._analytics.write_sla_report(report)
        except Exception as exc:  # metrics are best-effort; the results still return
            logger.warning("SLA report for batch %s not saved: %s", job.batch_id, exc)
        return results

    async def redeliver_pending_reviews(self, limit: int = 100) -> int:
        """Deliver review items parked while Redis was down. Never raises."""
        try:
            delivered = await redeliver_pending(self._audit, self._queue, limit)
        except Exception as exc:
            logger.warning("Pending reviews not redelivered yet: %s", exc)
            return 0
        if delivered:
            logger.info("Redelivered %d pending review item(s)", delivered)
        return delivered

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
        """
        Put item in front of reviewers: Redis, retried with backoff; if Redis stays
        down, park it in Postgres for redeliver_pending_reviews.
        """
        if item.route == ReviewRoute.auto_approve:
            return
        item.queued_at = datetime.now(timezone.utc).isoformat(timespec="microseconds")
        attempts = max(config.QUEUE_WRITE_ATTEMPTS, 1)
        for attempt in range(1, attempts + 1):
            try:
                await self._queue.enqueue(item)
                result.review_delivery = "queued"
                return
            except Exception as exc:
                last_exc = exc
                if attempt < attempts:
                    await asyncio.sleep(config.QUEUE_RETRY_BACKOFF_SECS * 2 ** (attempt - 1))
        self._warn(result, "review queue", last_exc)
        try:
            await self._audit.save_pending_review(item)
            result.review_delivery = "pending"
        except Exception as exc:
            result.review_delivery = "failed"
            self._warn(result, "pending reviews (document is in no review queue)", exc)

    @staticmethod
    def _warn(result: PipelineResult, target: str, exc: Exception) -> None:
        message = f"{result.document_id}: not written to {target}: {exc}"
        result.warnings.append(message)
        logger.warning(message)
