"""Pick the batch processor for the configured LLM provider."""
from __future__ import annotations

from typing import Optional

from extraction_pipeline.extraction.factory import resolve_provider


def create_batch_processor(provider: Optional[str] = None, client=None):
    """Return a batch processor for `provider` (default: config.LLM_PROVIDER)."""
    if resolve_provider(provider) == "anthropic":
        from extraction_pipeline.batch.claude_batch_processor import ClaudeBatchProcessor
        return ClaudeBatchProcessor(client=client)
    from extraction_pipeline.batch.batch_processor import BatchProcessor
    return BatchProcessor(client=client)
