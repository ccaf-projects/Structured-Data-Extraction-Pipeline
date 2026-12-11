"""Pick the extraction engine for the configured LLM provider."""
from __future__ import annotations

from typing import Optional

from extraction_pipeline import config
from extraction_pipeline.extraction.base import Extractor


PROVIDERS = ("openai", "anthropic")


def resolve_provider(provider: Optional[str] = None) -> str:
    name = (provider or config.LLM_PROVIDER).strip().lower()
    if name not in PROVIDERS:
        raise ValueError(f"Unknown LLM provider '{name}'. Expected one of: {', '.join(PROVIDERS)}")
    return name


def create_engine(provider: Optional[str] = None, client=None) -> Extractor:
    """Return an engine with the extract() contract for `provider` (default: config)."""
    name = resolve_provider(provider)
    if name == "anthropic":
        from extraction_pipeline.extraction.claude_engine import ClaudeExtractionEngine
        return ClaudeExtractionEngine(client=client)
    from extraction_pipeline.extraction.openai_engine import OpenAIExtractionEngine
    return OpenAIExtractionEngine(client=client)
