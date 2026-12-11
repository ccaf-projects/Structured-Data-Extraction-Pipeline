"""
Claude (Anthropic) provider: the extraction engine, the Message Batches processor,
and the factories that pick a provider from config. A fake AsyncAnthropic-shaped
client records requests so no API key is needed.
"""
from __future__ import annotations

import copy
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from extraction_pipeline import config
from extraction_pipeline.batch.batch_processor import BatchProcessor
from extraction_pipeline.batch.claude_batch_processor import ClaudeBatchProcessor
from extraction_pipeline.batch.factory import create_batch_processor
from extraction_pipeline.extraction.claude_engine import ClaudeExtractionEngine
from extraction_pipeline.extraction.base import ExtractionResponseError
from extraction_pipeline.extraction.openai_engine import OpenAIExtractionEngine
from extraction_pipeline.extraction.factory import create_engine
from extraction_pipeline.extraction.few_shot import FewShotLibrary
from extraction_pipeline.extraction.tool_schema import EXTRACTION_JSON_SCHEMA
from extraction_pipeline.schemas.batch import BatchRequest
from extraction_pipeline.tests.conftest import make_raw_extraction
from extraction_pipeline.validation.orchestrator import ValidationRetryOrchestrator

CREATED = datetime(2026, 12, 1, 12, 0, 0, tzinfo=timezone.utc)


def _message(text: str | None = None, stop_reason: str = "end_turn"):
    text = text if text is not None else json.dumps(make_raw_extraction())
    return SimpleNamespace(
        stop_reason=stop_reason,
        content=[SimpleNamespace(type="thinking", thinking=""),
                 SimpleNamespace(type="text", text=text)],
    )


class FakeClaude:
    """Mimics the parts of anthropic.AsyncAnthropic the pipeline uses."""

    def __init__(self, replies=None, batch_outcomes=None) -> None:
        self.create_calls: list[dict] = []
        self.batch_calls: list[dict] = []
        self._replies = list(replies or [_message()])
        self._outcomes = list(batch_outcomes or [])
        self._batches: dict[str, tuple] = {}
        self.retrieve_count = 0
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))
        self.messages = SimpleNamespace(batches=SimpleNamespace(
            create=self._batch_create, retrieve=self._batch_retrieve, results=self._batch_results,
        ))

    async def _create(self, **kwargs):
        self.create_calls.append(kwargs)
        return self._replies[min(len(self.create_calls), len(self._replies)) - 1]

    async def _batch_create(self, *, requests):
        self.batch_calls.append({"requests": copy.deepcopy(requests)})
        batch_id = f"msgbatch_{len(self.batch_calls)}"
        self._batches[batch_id] = self._outcomes[len(self.batch_calls) - 1]
        return SimpleNamespace(id=batch_id, processing_status="in_progress", created_at=CREATED)

    async def _batch_retrieve(self, batch_id):
        self.retrieve_count += 1
        return SimpleNamespace(id=batch_id, processing_status="ended", created_at=CREATED,
                               ended_at=CREATED + timedelta(seconds=42))

    async def _batch_results(self, batch_id):
        rows = self._batches[batch_id]

        async def gen():
            for row in rows:
                yield row
        return gen()


def _succeeded(custom_id: str, text: str | None = None):
    text = text if text is not None else json.dumps(make_raw_extraction(document_id=custom_id))
    return SimpleNamespace(custom_id=custom_id,
                           result=SimpleNamespace(type="succeeded", message=_message(text)))


def _errored(custom_id: str, error_type: str = "overloaded_error"):
    return SimpleNamespace(custom_id=custom_id, result=SimpleNamespace(
        type="errored", error=SimpleNamespace(error=SimpleNamespace(type=error_type, message="x"))))


def _expired(custom_id: str):
    return SimpleNamespace(custom_id=custom_id, result=SimpleNamespace(type="expired"))


def _walk(node):
    if isinstance(node, dict):
        yield node
        for v in node.values():
            yield from _walk(v)
    elif isinstance(node, list):
        for v in node:
            yield from _walk(v)


def _docs(n: int) -> list[BatchRequest]:
    return [BatchRequest(custom_id=f"doc-{i}", document_id=f"doc-{i}", document_text=f"Invoice #{i}")
            for i in range(1, n + 1)]


# ── Engine request shape ─────────────────────────────────────────────────────

async def test_claude_engine_uses_structured_output_not_forced_tool():
    client = FakeClaude()
    await ClaudeExtractionEngine(client=client).extract("doc-1", "Invoice Total: USD 4,592.50", [])

    call = client.create_calls[0]
    assert call["model"] == config.ANTHROPIC_MODEL
    assert "tool_choice" not in call and "tools" not in call
    fmt = call["output_config"]["format"]
    assert fmt["type"] == "json_schema"
    assert call["output_config"]["effort"] == config.ANTHROPIC_EFFORT
    assert call["messages"][-1] == {"role": "user", "content": "DOCUMENT ID: doc-1\n\nInvoice Total: USD 4,592.50"}


def test_claude_schema_drops_unsupported_numeric_constraints_only():
    from extraction_pipeline.extraction.claude_engine import CLAUDE_OUTPUT_SCHEMA

    assert not any("minimum" in n or "maximum" in n for n in _walk(CLAUDE_OUTPUT_SCHEMA))
    assert set(CLAUDE_OUTPUT_SCHEMA["required"]) == set(EXTRACTION_JSON_SCHEMA["required"])
    assert any("minimum" in n for n in _walk(EXTRACTION_JSON_SCHEMA)), "source schema must be untouched"


async def test_claude_engine_opts_into_refusal_fallbacks():
    client = FakeClaude()
    await ClaudeExtractionEngine(client=client).extract("doc-1", "text", [])

    call = client.create_calls[0]
    assert "server-side-fallback-2026-07-01" in call["betas"]
    assert call["extra_body"] == {"fallbacks": "default"}


async def test_claude_engine_converts_few_shot_to_plain_turns():
    client = FakeClaude()
    few_shot = FewShotLibrary().get_examples("Invoice Total: $500")

    await ClaudeExtractionEngine(client=client).extract("doc-1", "Invoice Total: $500", few_shot)

    messages = client.create_calls[0]["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant", "user", "assistant", "user"]
    assert all(isinstance(m["content"], str) for m in messages)
    assert json.loads(messages[1]["content"])["document_id"].startswith("ex-")


async def test_claude_engine_retry_includes_feedback():
    client = FakeClaude()
    await ClaudeExtractionEngine(client=client).extract(
        "doc-1", "Body text", [], error_feedback="currency must be provided", attempt_number=2)

    content = client.create_calls[0]["messages"][-1]["content"]
    assert "Body text" in content and "currency must be provided" in content


# ── Engine response handling ─────────────────────────────────────────────────

async def test_claude_engine_returns_parsed_json():
    raw = make_raw_extraction(document_id="doc-9")
    result = await ClaudeExtractionEngine(client=FakeClaude([_message(json.dumps(raw))])).extract(
        "doc-9", "text", [])
    assert result == raw


@pytest.mark.parametrize("message, match", [
    (_message(stop_reason="refusal"), "refus"),
    (_message('{"document_id": "doc-1", ', stop_reason="max_tokens"), "max_tokens"),
    (_message("not json at all"), "JSON"),
])
async def test_claude_engine_raises_typed_error_for_unusable_reply(message, match):
    with pytest.raises(ExtractionResponseError, match=match):
        await ClaudeExtractionEngine(client=FakeClaude([message])).extract("doc-1", "text", [])


async def test_orchestrator_runs_end_to_end_on_claude():
    raw = make_raw_extraction(document_id="doc-1")
    engine = ClaudeExtractionEngine(client=FakeClaude([_message(json.dumps(raw))]))

    doc, metrics = await ValidationRetryOrchestrator(engine=engine).extract_with_retry(
        "doc-1", "Invoice Total: USD 4,592.50")

    assert doc.invoice_total == 4592.50 and metrics.final_status == "success"


# ── Factories ────────────────────────────────────────────────────────────────

def test_create_engine_picks_provider():
    assert isinstance(create_engine("anthropic", client=FakeClaude()), ClaudeExtractionEngine)
    assert isinstance(create_engine("openai", client=object()), OpenAIExtractionEngine)


def test_create_engine_defaults_to_configured_provider(monkeypatch):
    monkeypatch.setattr(config, "LLM_PROVIDER", "anthropic")
    assert isinstance(create_engine(client=FakeClaude()), ClaudeExtractionEngine)


def test_create_engine_rejects_unknown_provider():
    with pytest.raises(ValueError, match="gemini"):
        create_engine("gemini")


def test_create_batch_processor_picks_provider():
    assert isinstance(create_batch_processor("anthropic", client=FakeClaude()), ClaudeBatchProcessor)
    openai_client = SimpleNamespace(batches=SimpleNamespace(retrieve=None))
    assert isinstance(create_batch_processor("openai", client=openai_client), BatchProcessor)


# ── Message Batches ──────────────────────────────────────────────────────────

async def test_claude_batch_submits_requests_with_custom_ids():
    client = FakeClaude(batch_outcomes=[[]])
    batch_id = await ClaudeBatchProcessor(client=client).submit_batch(_docs(2))

    assert batch_id == "msgbatch_1"
    requests = client.batch_calls[0]["requests"]
    assert [r["custom_id"] for r in requests] == ["doc-1", "doc-2"]
    params = requests[0]["params"]
    assert params["model"] == config.ANTHROPIC_BATCH_MODEL
    assert params["output_config"]["format"]["type"] == "json_schema"
    assert "extra_body" not in params and "fallbacks" not in params  # Batches rejects fallbacks


async def test_claude_batch_collects_every_outcome():
    client = FakeClaude(batch_outcomes=[[
        _succeeded("doc-1"), _errored("doc-2"), _expired("doc-3"),
        _succeeded("doc-4", text="{broken"),
    ]])
    processor = ClaudeBatchProcessor(client=client)

    job = await processor.poll_until_complete(await processor.submit_batch(_docs(5)))

    assert job.submitted_count == 5
    assert job.completed_count == 1
    assert job.failed_custom_ids == ["doc-2", "doc-3", "doc-4", "doc-5"]
    types = {r.custom_id: r.error_type for r in job.results if not r.success}
    assert types == {"doc-2": "overloaded_error", "doc-3": "expired",
                     "doc-4": "malformed_response", "doc-5": "missing_result"}
    [ok] = [r for r in job.results if r.success]
    assert ok.latency_ms == 42_000
    assert ok.extracted_data["document_id"] == "doc-1"


async def test_claude_batch_recovers_failed_requests():
    client = FakeClaude(batch_outcomes=[
        [_succeeded("doc-1"), _errored("doc-2")],
        [_succeeded("doc-2")],
    ])

    job, recovery = await ClaudeBatchProcessor(client=client).process_batch(_docs(2))

    assert job.failed_custom_ids == ["doc-2"]
    assert [r["custom_id"] for r in client.batch_calls[1]["requests"]] == ["doc-2"]
    assert recovery is not None and recovery.completed_count == 1
