"""
Checks that what we send to OpenAI is a request the API accepts.

The rest of the suite mocks OpenAIExtractionEngine.extract, so it never sees the real
prompt, message sequence or tool schema. These tests drive the real engine with
a fake client and assert the constraints the Chat Completions API enforces.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from extraction_pipeline.extraction.base import ExtractionResponseError
from extraction_pipeline.extraction.openai_engine import OpenAIExtractionEngine
from extraction_pipeline.extraction.few_shot import ALL_EXAMPLES, FewShotLibrary
from extraction_pipeline.extraction.tool_schema import EXTRACTION_TOOL_DEFINITION
from extraction_pipeline.tests.conftest import make_raw_extraction


class FakeChatClient:
    """Records create() kwargs and replies with a tool call carrying `arguments`."""

    def __init__(self, arguments: str | None = None, tool_calls: bool = True) -> None:
        self.calls: list[dict] = []
        self._arguments = arguments if arguments is not None else json.dumps(make_raw_extraction())
        self._tool_calls = tool_calls
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs):
        self.calls.append(kwargs)
        tool_calls = (
            [SimpleNamespace(function=SimpleNamespace(arguments=self._arguments))]
            if self._tool_calls
            else None
        )
        message = SimpleNamespace(tool_calls=tool_calls, content="I could not do that.")
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def assert_tool_calls_answered(messages: list[dict]) -> None:
    """The API rejects an assistant tool_call not followed by a tool reply per id."""
    seen_ids: set[str] = set()
    for i, msg in enumerate(messages):
        if msg["role"] != "assistant" or not msg.get("tool_calls"):
            continue
        ids = [tc["id"] for tc in msg["tool_calls"]]
        assert not seen_ids & set(ids), f"tool_call id reused: {seen_ids & set(ids)}"
        seen_ids.update(ids)
        replies = messages[i + 1 : i + 1 + len(ids)]
        assert [r["role"] for r in replies] == ["tool"] * len(ids), (
            f"assistant tool_calls at index {i} not followed by tool messages"
        )
        assert [r["tool_call_id"] for r in replies] == ids


def assert_strict_schema(node, path: str = "$") -> None:
    """OpenAI strict mode: every object lists all properties as required, no extras."""
    if isinstance(node, dict):
        if node.get("type") == "object" and "properties" in node:
            assert node.get("additionalProperties") is False, f"{path}: additionalProperties"
            assert set(node.get("required", [])) == set(node["properties"]), (
                f"{path}: required must list every property; "
                f"missing {set(node['properties']) - set(node.get('required', []))}"
            )
        for key, value in node.items():
            assert_strict_schema(value, f"{path}.{key}")
    elif isinstance(node, list):
        for i, item in enumerate(node):
            assert_strict_schema(item, f"{path}[{i}]")


# ── Bug 1: retry prompt ──────────────────────────────────────────────────────

async def test_retry_attempt_sends_document_and_error_feedback():
    client = FakeChatClient()
    engine = OpenAIExtractionEngine(client=client)

    await engine.extract(
        document_id="doc-1",
        document_text="Invoice Total: USD 10.00",
        few_shot_messages=[],
        error_feedback="publication_date 'March 2024' must be ISO 8601",
        attempt_number=2,
    )

    user_content = client.calls[0]["messages"][-1]["content"]
    assert "Invoice Total: USD 10.00" in user_content
    assert "publication_date 'March 2024' must be ISO 8601" in user_content
    assert "Attempt 2" in user_content


# ── Bug 2: few-shot message sequence ─────────────────────────────────────────

@pytest.mark.parametrize("hint", ["Invoice Total: $500", "Abstract ... References:", "nothing"])
def test_few_shot_examples_answer_every_tool_call(hint):
    messages = FewShotLibrary().get_examples(hint)
    assert_tool_calls_answered(messages)


def test_all_few_shot_examples_together_have_unique_tool_call_ids():
    messages = [m for example in ALL_EXAMPLES.values() for m in example]
    assert_tool_calls_answered(messages)


async def test_engine_request_is_well_formed_with_few_shot():
    client = FakeChatClient()
    engine = OpenAIExtractionEngine(client=client)
    few_shot = FewShotLibrary().get_examples("Invoice Total: $500")

    await engine.extract("doc-1", "Invoice Total: $500", few_shot)

    messages = client.calls[0]["messages"]
    assert messages[0]["role"] == "system"
    assert messages[-1]["role"] == "user"
    assert_tool_calls_answered(messages)


# ── Bug 3: strict tool schema ────────────────────────────────────────────────

def test_tool_schema_satisfies_strict_mode():
    assert EXTRACTION_TOOL_DEFINITION["function"]["strict"] is True
    assert_strict_schema(EXTRACTION_TOOL_DEFINITION["function"]["parameters"])


# ── Engine robustness: bad model responses ───────────────────────────────────

async def test_engine_raises_typed_error_when_no_tool_call():
    engine = OpenAIExtractionEngine(client=FakeChatClient(tool_calls=False))
    with pytest.raises(ExtractionResponseError, match="tool call"):
        await engine.extract("doc-1", "text", [])


async def test_engine_raises_typed_error_on_malformed_json():
    engine = OpenAIExtractionEngine(client=FakeChatClient(arguments='{"document_id": "doc-1", '))
    with pytest.raises(ExtractionResponseError, match="JSON"):
        await engine.extract("doc-1", "text", [])
