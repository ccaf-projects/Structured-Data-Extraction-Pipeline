from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, model_validator

from extraction_pipeline.schemas.extraction import ExtractedDocument
from extraction_pipeline.schemas.review import ReviewDecision, ReviewRoute


class ReviewQueueResponse(BaseModel):
    document_id: str
    route: ReviewRoute
    overall_confidence: float
    flagged_fields: list[str]
    extracted_data: dict
    error_messages: list[str] = []


# Fields a reviewer can correct: the extracted values, not the id or the model's scores.
CORRECTABLE_FIELDS = frozenset(ExtractedDocument.model_fields) - {"document_id", "confidence_scores"}


class ReviewSubmitRequest(BaseModel):
    """
    corrections maps field name → corrected value. Calibration counts a field as wrong
    when it appears here, so: "correct" needs at least one, "approve" takes none, and
    every key must be a real field.
    """
    decision: ReviewDecision
    corrections: Optional[dict] = None
    reviewer_id: Optional[str] = None

    @model_validator(mode="after")
    def corrections_match_decision(self) -> "ReviewSubmitRequest":
        if self.decision == ReviewDecision.correct and not self.corrections:
            raise ValueError("decision 'correct' needs at least one field in corrections")
        if self.decision == ReviewDecision.approve and self.corrections:
            raise ValueError("decision 'approve' takes no corrections; use 'correct'")
        unknown = sorted(set(self.corrections or {}) - CORRECTABLE_FIELDS)
        if unknown:
            raise ValueError(
                f"unknown fields in corrections: {unknown}; allowed: {sorted(CORRECTABLE_FIELDS)}"
            )
        return self


class ReviewSubmitResponse(BaseModel):
    document_id: str
    decision: ReviewDecision
    warnings: list[str] = []


class DashboardMetrics(BaseModel):
    total_extractions: int
    success_rate: float
    auto_approved_rate: float
    qa_sample_rate: float
    human_review_rate: float
    avg_confidence: float
    avg_latency_ms: float
    p95_latency_ms: float
    validation_failure_rate: float
    retry_success_rate: float
