"""FastAPI application for human review queue management and analytics dashboard."""
from __future__ import annotations

import logging
from typing import Optional

from fastapi import FastAPI, HTTPException, Query

from extraction_pipeline.review.models import (
    DashboardMetrics,
    ReviewQueueResponse,
    ReviewSubmitRequest,
    ReviewSubmitResponse,
)
from extraction_pipeline.review.queue import ReviewQueueManager, redeliver_pending
from extraction_pipeline.routing.calibration import CalibrationReport, build_report
from extraction_pipeline.routing.calibration import load_rows as _load_calibration_rows
from extraction_pipeline.schemas.review import ReviewRoute
from extraction_pipeline.storage.audit_log import AuditLogger

logger = logging.getLogger(__name__)

app = FastAPI(title="Extraction Review API", version="1.0.0")
_queue = ReviewQueueManager()
_audit = AuditLogger()


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


async def _read_queue(route: ReviewRoute, limit: int) -> list[ReviewQueueResponse]:
    """
    Deliver any items parked while Redis was down (best-effort), then read the queue.
    Redis unavailable → 503, so the client knows to retry rather than see an empty queue.
    """
    try:
        await redeliver_pending(_audit, _queue)
    except Exception as exc:
        logger.warning("Pending reviews not redelivered yet: %s", exc)
    try:
        items = await _queue.dequeue_batch(route, count=limit)
    except Exception as exc:
        logger.warning("Review queue %s unavailable: %s", route.value, exc)
        raise HTTPException(status_code=503, detail="Review queue unavailable. Retry.") from exc
    return [ReviewQueueResponse(**i.model_dump()) for i in items]


_LIMIT = Query(20, ge=1, le=200, description="How many items, lowest confidence first")


@app.get("/queue/human-review", response_model=list[ReviewQueueResponse])
async def get_human_review_queue(limit: int = _LIMIT) -> list[ReviewQueueResponse]:
    """Return lowest-confidence-first items requiring human review."""
    return await _read_queue(ReviewRoute.human_review, limit)


@app.get("/queue/qa-sample", response_model=list[ReviewQueueResponse])
async def get_qa_sample_queue(limit: int = _LIMIT) -> list[ReviewQueueResponse]:
    """Return items routed to QA sampling."""
    return await _read_queue(ReviewRoute.qa_sample, limit)


@app.post("/review/{document_id}", response_model=ReviewSubmitResponse)
async def submit_review(document_id: str, body: ReviewSubmitRequest) -> ReviewSubmitResponse:
    """
    Record a review decision in the audit log, then take the document off both queues.
    If the decision can't be stored, the document stays queued and the call returns
    503, so the reviewer can submit again instead of the decision being lost. Once it
    is stored the call succeeds: if the queue can't be updated, the response carries a
    warning instead of an error, so the reviewer doesn't record the decision twice.
    """
    try:
        await _audit.log_review(document_id, body.decision, body.corrections, body.reviewer_id)
    except Exception as exc:
        logger.warning("Review of %s not written to audit log: %s", document_id, exc)
        raise HTTPException(
            status_code=503,
            detail="Review decision could not be recorded; the document is still queued. Retry.",
        ) from exc
    warnings: list[str] = []
    for route in (ReviewRoute.human_review, ReviewRoute.qa_sample):
        try:
            await _queue.remove(route, document_id)
        except Exception as exc:
            logger.warning("Reviewed %s not removed from %s: %s", document_id, route.value, exc)
            warnings.append(
                f"Decision recorded, but the document may still show in {route.value}; "
                "do not resubmit."
            )
    return ReviewSubmitResponse(document_id=document_id, decision=body.decision, warnings=warnings)


@app.get("/analytics/calibration", response_model=CalibrationReport)
async def get_calibration(
    since_days: Optional[int] = Query(None, ge=1, le=3650, description="Only reviews from the last N days"),
) -> CalibrationReport:
    """How often reviewers found each confidence band right, and a suggested threshold."""
    try:
        rows = await _load_calibration_rows(since_days=since_days)
    except Exception as exc:
        logger.warning("Calibration rows not loaded: %s", exc)
        raise HTTPException(status_code=503, detail="Review data unavailable.") from exc
    return build_report(rows)


@app.get("/analytics/dashboard", response_model=DashboardMetrics)
async def get_dashboard() -> DashboardMetrics:
    """Aggregated quality metrics. Not implemented yet: returns zeros."""
    return DashboardMetrics(
        total_extractions=0,
        success_rate=0.0,
        auto_approved_rate=0.0,
        qa_sample_rate=0.0,
        human_review_rate=0.0,
        avg_confidence=0.0,
        avg_latency_ms=0.0,
        p95_latency_ms=0.0,
        validation_failure_rate=0.0,
        retry_success_rate=0.0,
    )
