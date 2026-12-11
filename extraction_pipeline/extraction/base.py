"""What every extraction engine provides, whichever LLM provider it calls."""
from __future__ import annotations

from typing import Optional, Protocol


class ExtractionResponseError(Exception):
    """The model's reply held no usable extraction (no JSON, a refusal, or truncated)."""


class Extractor(Protocol):
    async def extract(
        self,
        document_id: str,
        document_text: str,
        few_shot_messages: list[dict],
        error_feedback: Optional[str] = None,
        attempt_number: int = 1,
    ) -> dict:
        """Return the raw extraction dict, or raise ExtractionResponseError."""
        ...
