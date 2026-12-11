"""
AuditLogger — writes extraction runs, field confidence scores, failures and review
decisions to PostgreSQL (tables in storage/db.py). Errors propagate: callers decide
whether a database outage should stop them (ExtractionPipeline reports and continues).
"""
from __future__ import annotations

import json
from typing import Optional

from extraction_pipeline.schemas.extraction import ExtractedDocument
from extraction_pipeline.schemas.review import ReviewDecision, ReviewQueueItem
from extraction_pipeline.schemas.validation import ExtractionMetrics


class AuditLogger:
    def __init__(self, pool=None) -> None:
        self._pool = pool

    async def _get_pool(self):
        if self._pool is None:
            from extraction_pipeline.storage.db import get_pool
            self._pool = await get_pool()
        return self._pool

    async def log_extraction(
        self,
        doc: ExtractedDocument,
        metrics: ExtractionMetrics,
        route: str,
        batch_id: Optional[str] = None,
    ) -> Optional[int]:
        """Record a successful extraction. Returns the extraction_runs row id."""
        pool = await self._get_pool()
        row = await pool.fetchrow(
            """
            INSERT INTO extraction_runs
                (document_id, document_type, attempt_number, retry_count,
                 success, route, overall_confidence, latency_ms, batch_id, custom_id)
            VALUES ($1, $2, $3, $4, TRUE, $5, $6, $7, $8, $9)
            RETURNING id
            """,
            doc.document_id,
            doc.document_type.value,
            metrics.attempt_count,
            metrics.retry_count,
            route,
            doc.confidence_scores.overall,
            metrics.processing_time_ms,
            batch_id,
            doc.document_id,
        )
        return row["id"] if row else None

    async def log_field_scores(
        self,
        doc: ExtractedDocument,
        extraction_run_id: Optional[int] = None,
    ) -> None:
        pool = await self._get_pool()
        rows = [
            (extraction_run_id, doc.document_id, field, conf, getattr(doc, field, None) is None)
            for field, conf in doc.confidence_scores.model_dump().items()
            if field != "overall"
        ]
        await pool.executemany(
            """
            INSERT INTO field_confidence_scores
                (extraction_run_id, document_id, field_name, confidence, is_null)
            VALUES ($1, $2, $3, $4, $5)
            """,
            rows,
        )

    async def log_failure(
        self,
        document_id: str,
        route: str,
        failure_modes: list[str],
        error_messages: list[str],
        attempt_count: int = 0,
        batch_id: Optional[str] = None,
    ) -> None:
        """Record an extraction that never produced a valid document."""
        pool = await self._get_pool()
        await pool.execute(
            """
            INSERT INTO extraction_runs
                (document_id, attempt_number, success, failure_mode, error_messages,
                 route, batch_id, custom_id)
            VALUES ($1, $2, FALSE, $3, $4, $5, $6, $1)
            """,
            document_id,
            max(attempt_count, 1),
            ",".join(failure_modes) or None,
            error_messages,
            route,
            batch_id,
        )

    async def log_review(
        self,
        document_id: str,
        decision: ReviewDecision,
        corrections: Optional[dict] = None,
        reviewer_id: Optional[str] = None,
    ) -> None:
        """
        Record a review decision, linked to the document's latest successful extraction
        (the one in the queue) so calibration scores exactly what was reviewed.
        extraction_run_id is NULL when no successful run exists, e.g. a document whose
        extraction failed and that a human extracted by hand.
        """
        pool = await self._get_pool()
        await pool.execute(
            """
            INSERT INTO review_decisions
                (document_id, extraction_run_id, reviewer_id, decision, corrections)
            VALUES (
                $1,
                (SELECT id FROM extraction_runs
                 WHERE document_id = $1 AND success
                 ORDER BY created_at DESC, id DESC LIMIT 1),
                $2, $3, $4
            )
            """,
            document_id,
            reviewer_id,
            decision.value,
            json.dumps(corrections) if corrections is not None else None,
        )

    # ── Pending reviews: queue items parked while Redis is unavailable ──────

    async def save_pending_review(self, item: ReviewQueueItem) -> None:
        pool = await self._get_pool()
        await pool.execute(
            "INSERT INTO pending_reviews (document_id, payload) VALUES ($1, $2)",
            item.document_id,
            json.dumps(item.model_dump()),
        )

    async def pending_reviews(self, limit: int = 100) -> list[tuple[int, object]]:
        """Oldest first, so a later item for the same document is delivered last."""
        pool = await self._get_pool()
        rows = await pool.fetch(
            "SELECT id, payload FROM pending_reviews ORDER BY id LIMIT $1", max(int(limit), 1)
        )
        return [(r["id"], r["payload"]) for r in rows]

    async def delete_pending_review(self, row_id: int) -> None:
        pool = await self._get_pool()
        await pool.execute("DELETE FROM pending_reviews WHERE id = $1", row_id)
