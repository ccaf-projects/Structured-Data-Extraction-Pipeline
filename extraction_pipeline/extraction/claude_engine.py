"""
Claude (Anthropic) extraction engine — the same extract() contract as the OpenAI
OpenAIExtractionEngine, so the orchestrator and batch path work with either provider.

Claude Opus 5.5 rejects a forced tool_choice, so instead of a forced tool call this
uses structured outputs (output_config.format), which constrains the reply to the
extraction JSON schema.
"""
from __future__ import annotations

import copy
import json
from typing import Optional

import anthropic

from extraction_pipeline import config
from extraction_pipeline.extraction.base import ExtractionResponseError
from extraction_pipeline.extraction.prompts import RETRY_PROMPT_TEMPLATE, SYSTEM_PROMPT
from extraction_pipeline.extraction.tool_schema import EXTRACTION_JSON_SCHEMA

# Structured outputs don't support numeric range keywords; the validation stack
# (JSON Schema + Pydantic) still enforces the 0–1 confidence ranges.
_UNSUPPORTED_KEYWORDS = {"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf"}

# Asks the API to re-run a declined request on a fallback model, chosen by refusal category.
_FALLBACK_BETA = "server-side-fallback-2026-07-01"


def _strip_unsupported(node):
    if isinstance(node, dict):
        return {k: _strip_unsupported(v) for k, v in node.items() if k not in _UNSUPPORTED_KEYWORDS}
    if isinstance(node, list):
        return [_strip_unsupported(v) for v in node]
    return node


CLAUDE_OUTPUT_SCHEMA: dict = _strip_unsupported(copy.deepcopy(EXTRACTION_JSON_SCHEMA))


def to_claude_messages(few_shot_messages: list[dict]) -> list[dict]:
    """
    Convert the OpenAI-format few-shot examples (user / assistant tool_call / tool reply)
    into plain user/assistant turns whose assistant content is the expected JSON.
    """
    converted: list[dict] = []
    for msg in few_shot_messages:
        if msg["role"] == "user":
            converted.append({"role": "user", "content": msg["content"]})
        elif msg["role"] == "assistant" and msg.get("tool_calls"):
            arguments = msg["tool_calls"][0]["function"]["arguments"]
            converted.append({"role": "assistant", "content": arguments})
        # tool replies have no Claude equivalent without a tool call; drop them
    return converted


def parse_claude_message(message) -> dict:
    """
    Return the extraction dict from a Claude reply. Raises ExtractionResponseError
    for a refusal, a truncated reply, or text that isn't a JSON object.
    """
    if message.stop_reason == "refusal":
        raise ExtractionResponseError("Claude refused to extract this document")
    if message.stop_reason == "max_tokens":
        raise ExtractionResponseError(
            "Claude reply hit max_tokens before the JSON was complete"
        )
    text = next((b.text for b in message.content if b.type == "text"), None)
    if text is None:
        raise ExtractionResponseError("Claude reply contained no text block")
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ExtractionResponseError(f"Claude reply is not valid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ExtractionResponseError("Claude reply is not a JSON object")
    return parsed


def _user_content(
    document_id: str,
    document_text: str,
    error_feedback: Optional[str],
    attempt_number: int,
) -> str:
    document = f"DOCUMENT ID: {document_id}\n\n{document_text}"
    if error_feedback and attempt_number > 1:
        return RETRY_PROMPT_TEMPLATE.format(
            original_document_content=document,
            attempt_number=attempt_number,
            max_retries=config.MAX_RETRIES,
            error_list=error_feedback,
        )
    return document


class ClaudeExtractionEngine:
    """Wraps a single Claude Messages API call with structured JSON output."""

    def __init__(self, client: Optional[anthropic.AsyncAnthropic] = None) -> None:
        self._client = client or anthropic.AsyncAnthropic()

    def _params(self, model: str, messages: list[dict]) -> dict:
        return {
            "model": model,
            "max_tokens": config.ANTHROPIC_MAX_TOKENS,
            "system": SYSTEM_PROMPT,
            "messages": messages,
            "output_config": {
                "effort": config.ANTHROPIC_EFFORT,
                "format": {"type": "json_schema", "schema": CLAUDE_OUTPUT_SCHEMA},
            },
        }

    async def extract(
        self,
        document_id: str,
        document_text: str,
        few_shot_messages: list[dict],
        error_feedback: Optional[str] = None,
        attempt_number: int = 1,
    ) -> dict:
        messages = to_claude_messages(few_shot_messages) + [{
            "role": "user",
            "content": _user_content(document_id, document_text, error_feedback, attempt_number),
        }]
        response = await self._client.beta.messages.create(
            **self._params(config.ANTHROPIC_MODEL, messages),
            betas=[_FALLBACK_BETA],
            # The installed SDK has no `fallbacks` keyword yet, so it goes in the body.
            extra_body={"fallbacks": "default"},
        )
        return parse_claude_message(response)

    def build_batch_request_params(
        self,
        document_id: str,
        document_text: str,
        few_shot_messages: list[dict],
    ) -> dict:
        """Params for one Message Batches request (the Batches API rejects fallbacks)."""
        messages = to_claude_messages(few_shot_messages) + [{
            "role": "user",
            "content": _user_content(document_id, document_text, None, 1),
        }]
        return self._params(config.ANTHROPIC_BATCH_MODEL, messages)
