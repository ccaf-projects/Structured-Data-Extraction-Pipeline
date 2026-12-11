"""Pick the extraction engine for the configured LLM provider."""
from __future__ import annotations

from typing import Optional

from extraction_pipeline import config

PROVIDERS = ("openai", "anthropic")


def resolve_provider(provider: Optional[str] = None) -> str:
    name = (provider or config.LLM_PROVIDER).strip().lower()
    if name not in PROVIDERS:
        raise ValueError(f"Unknown LLM provider '{name}'. Expected one of: {', '.join(PROVIDERS)}")
    return name


def create_engine(provider: Optional[str] = None, client=None):
    """Return an engine with the extract() contract for `provider` (default: config)."""
    name = resolve_provider(provider)
    if name == "anthropic":
        from extraction_pipeline.extraction.claude_engine import ClaudeExtractionEngine
        return ClaudeExtractionEngine(client=client)
    from extraction_pipeline.extraction.engine import ExtractionEngine
    return ExtractionEngine(client=client)
