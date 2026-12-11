from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel


class ReviewRoute(str, Enum):
    auto_approve = "auto_approve"
    qa_sample = "qa_sample"
    human_review = "human_review"


class ReviewQueueItem(BaseModel):
    document_id: str
    route: ReviewRoute
    overall_confidence: float
    flagged_fields: list[str] = []
    extracted_data: dict = {}
    error_messages: list[str] = []  # set when extraction failed and a human must do it
    queued_at: Optional[str] = None  # ISO 8601 UTC; the newer entry wins in the queue


class ReviewDecision(str, Enum):
    approve = "approve"
    reject = "reject"
    correct = "correct"
