from __future__ import annotations

import json
from typing import Optional

import openai

from extraction_pipeline import config
from extraction_pipeline.extraction.prompts import SYSTEM_PROMPT, RETRY_PROMPT_TEMPLATE
from extraction_pipeline.extraction.tool_schema import EXTRACTION_TOOL_DEFINITION


class ExtractionResponseError(Exception):
    """The model's reply carried no usable extract_document tool call."""


def parse_tool_arguments(tool_calls) -> dict:
    """
    Decode the extract_document arguments from a message's tool_calls.
    Accepts SDK objects or the plain dicts found in batch output files.
    Raises ExtractionResponseError instead of IndexError/JSONDecodeError so the
    orchestrator can treat a bad reply as a retryable failure.
    """
    if not tool_calls:
        raise ExtractionResponseError("Model reply contained no tool call")
    call = tool_calls[0]
    function = call["function"] if isinstance(call, dict) else call.function
    arguments = function["arguments"] if isinstance(function, dict) else function.arguments
    try:
        parsed = json.loads(arguments)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ExtractionResponseError(f"Tool call arguments are not valid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ExtractionResponseError("Tool call arguments are not a JSON object")
    return parsed


class ExtractionEngine:
    """Wraps a single OpenAI Chat Completions tool-use call."""

    def __init__(self, client: Optional[openai.AsyncOpenAI] = None) -> None:
        self._client = client or openai.AsyncOpenAI(api_key=config.OPENAI_API_KEY)

    async def extract(
        self,
        document_id: str,
        document_text: str,
        few_shot_messages: list[dict],
        error_feedback: Optional[str] = None,
        attempt_number: int = 1,
    ) -> dict:
        """
        Call OpenAI Chat Completions with strict tool-use.
        Returns the parsed tool call arguments; raises ExtractionResponseError
        when the reply has no usable tool call.
        """
        if error_feedback and attempt_number > 1:
            user_content = RETRY_PROMPT_TEMPLATE.format(
                original_document_content=f"DOCUMENT ID: {document_id}\n\n{document_text}",
                attempt_number=attempt_number,
                max_retries=config.MAX_RETRIES,
                error_list=error_feedback,
            )
        else:
            user_content = f"DOCUMENT ID: {document_id}\n\n{document_text}"

        messages = few_shot_messages + [{"role": "user", "content": user_content}]

        response = await self._client.chat.completions.create(
            model=config.OPENAI_MODEL,
            messages=[{"role": "system", "content": SYSTEM_PROMPT}] + messages,
            tools=[EXTRACTION_TOOL_DEFINITION],
            tool_choice={"type": "function", "function": {"name": "extract_document"}},
            temperature=0.0,
        )

        return parse_tool_arguments(response.choices[0].message.tool_calls)

    def build_batch_request_body(
        self,
        document_id: str,
        document_text: str,
        few_shot_messages: list[dict],
    ) -> dict:
        """Build the request body for one line of a Batch API input file."""
        user_content = f"DOCUMENT ID: {document_id}\n\n{document_text}"
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages += few_shot_messages
        messages += [{"role": "user", "content": user_content}]

        return {
            "model": config.OPENAI_BATCH_MODEL,
            "messages": messages,
            "tools": [EXTRACTION_TOOL_DEFINITION],
            "tool_choice": {"type": "function", "function": {"name": "extract_document"}},
            "temperature": 0.0,
        }
