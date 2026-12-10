"""
BatchProcessor against a fake that behaves like the OpenAI Batch API:
input uploaded as a JSONL file, results split across output_file_id and
error_file_id, and per-request timestamps for latency.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from extraction_pipeline import config
from extraction_pipeline.batch.batch_poller import BatchPoller, BatchPollTimeoutError
from extraction_pipeline.batch.batch_processor import BatchProcessor
from extraction_pipeline.batch.sla_analyzer import SLAAnalyzer
from extraction_pipeline.schemas.batch import BatchJob, BatchRequest, BatchResult
from extraction_pipeline.tests.conftest import make_raw_extraction

CREATED_AT = 1_700_000_000


def _docs(n: int) -> list[BatchRequest]:
    return [
        BatchRequest(custom_id=f"doc-{i}", document_id=f"doc-{i}", document_text=f"Invoice #{i}")
        for i in range(1, n + 1)
    ]


def _ok(custom_id: str, created: int | None = CREATED_AT + 12, arguments: str | None = None) -> dict:
    body = {
        "choices": [{
            "message": {
                "tool_calls": [{
                    "function": {
                        "arguments": arguments
                        if arguments is not None
                        else json.dumps(make_raw_extraction(document_id=custom_id))
                    }
                }]
            }
        }]
    }
    if created is not None:
        body["created"] = created
    return {"custom_id": custom_id, "response": {"status_code": 200, "body": body}, "error": None}


def _http_error(custom_id: str, status: int = 429) -> dict:
    return {
        "custom_id": custom_id,
        "response": {"status_code": status, "body": {"error": {"message": "Rate limited"}}},
        "error": None,
    }


def _request_error(custom_id: str) -> dict:
    return {"custom_id": custom_id, "response": None,
            "error": {"code": "server_error", "message": "boom"}}


class FakeBatchAPI:
    """Each batch's outcome is scripted in order: (status, output_rows, error_rows)."""

    def __init__(self, outcomes: list[tuple[str, list[dict], list[dict]]]) -> None:
        self._outcomes = list(outcomes)
        self.uploads: list[dict] = []
        self.create_calls: list[dict] = []
        self._batches: dict[str, SimpleNamespace] = {}
        self._files: dict[str, str] = {}
        self.files = SimpleNamespace(create=self._files_create, content=self._files_content)
        self.batches = SimpleNamespace(create=self._batches_create, retrieve=self._retrieve)

    async def _files_create(self, *, file, purpose):
        name, data = file
        file_id = f"file-in-{len(self.uploads)}"
        self.uploads.append({"id": file_id, "name": name, "purpose": purpose,
                             "lines": [json.loads(l) for l in data.decode().splitlines()]})
        return SimpleNamespace(id=file_id)

    async def _batches_create(self, **kwargs):
        self.create_calls.append(kwargs)
        n = len(self.create_calls)
        status, output, errors = self._outcomes[n - 1]
        out_id = f"file-out-{n}" if output else None
        err_id = f"file-err-{n}" if errors else None
        if out_id:
            self._files[out_id] = "\n".join(json.dumps(r) for r in output)
        if err_id:
            self._files[err_id] = "\n".join(json.dumps(r) for r in errors)
        batch = SimpleNamespace(
            id=f"batch-{n}", status=status, output_file_id=out_id, error_file_id=err_id,
            created_at=CREATED_AT, completed_at=CREATED_AT + 60 if status == "completed" else None,
            expired_at=CREATED_AT + 86400 if status == "expired" else None,
            failed_at=None, cancelled_at=None,
        )
        self._batches[batch.id] = batch
        return batch

    async def _retrieve(self, batch_id):
        return self._batches[batch_id]

    async def _files_content(self, file_id):
        return SimpleNamespace(text=self._files[file_id])


# ── Bug 4: submission goes through an uploaded JSONL file ───────────────────

async def test_submit_uploads_jsonl_and_creates_batch_from_file():
    api = FakeBatchAPI([("completed", [], [])])
    processor = BatchProcessor(client=api)

    batch_id = await processor.submit_batch(_docs(2))

    assert batch_id == "batch-1"
    [upload] = api.uploads
    assert upload["purpose"] == "batch"
    assert [line["custom_id"] for line in upload["lines"]] == ["doc-1", "doc-2"]
    assert all(line["url"] == "/v1/chat/completions" for line in upload["lines"])
    [call] = api.create_calls
    assert call == {"input_file_id": upload["id"], "endpoint": "/v1/chat/completions",
                    "completion_window": "24h"}


# ── Bug 5: every failure kind is detected and recovered ─────────────────────

async def test_requests_in_error_file_are_marked_failed():
    api = FakeBatchAPI([("completed", [_ok("doc-1"), _ok("doc-2")], [_request_error("doc-3")])])
    processor = BatchProcessor(client=api)

    job = await processor.poll_until_complete(await processor.submit_batch(_docs(3)))

    assert job.failed_custom_ids == ["doc-3"]
    assert (job.submitted_count, job.completed_count, job.failed_count) == (3, 2, 1)


async def test_non_200_responses_are_marked_failed():
    api = FakeBatchAPI([("completed", [_ok("doc-1"), _http_error("doc-2")], [])])
    processor = BatchProcessor(client=api)

    job = await processor.poll_until_complete(await processor.submit_batch(_docs(2)))

    assert job.failed_custom_ids == ["doc-2"]
    [failed] = [r for r in job.results if not r.success]
    assert failed.error_type == "http_429"


async def test_malformed_tool_arguments_are_marked_failed_not_raised():
    api = FakeBatchAPI([("completed", [_ok("doc-1", arguments="{not json")], [])])
    processor = BatchProcessor(client=api)

    job = await processor.poll_until_complete(await processor.submit_batch(_docs(1)))

    assert job.failed_custom_ids == ["doc-1"]


async def test_expired_batch_recovers_requests_with_no_result():
    api = FakeBatchAPI([
        ("expired", [_ok("doc-1")], []),
        ("completed", [_ok("doc-2"), _ok("doc-3")], []),
    ])
    processor = BatchProcessor(client=api)

    job, recovery = await processor.process_batch(_docs(3))

    assert job.status == "expired"
    assert job.submitted_count == 3
    assert job.failed_custom_ids == ["doc-2", "doc-3"]
    assert {r.error_type for r in job.results if not r.success} == {"batch_expired"}
    assert [line["custom_id"] for line in api.uploads[1]["lines"]] == ["doc-2", "doc-3"]
    assert recovery is not None and recovery.completed_count == 2


# ── Bug 6: latency comes from batch timestamps and is not discarded ─────────

async def test_latency_is_measured_from_batch_creation_to_response():
    api = FakeBatchAPI([("completed", [_ok("doc-1", created=CREATED_AT + 12),
                                       _ok("doc-2", created=None)], [])])
    processor = BatchProcessor(client=api)

    job = await processor.poll_until_complete(await processor.submit_batch(_docs(2)))

    latencies = {r.custom_id: r.latency_ms for r in job.results}
    assert latencies == {"doc-1": 12_000, "doc-2": 60_000}  # doc-2 falls back to completed_at


def test_sla_analyzer_keeps_successful_results_with_zero_latency():
    results = [
        BatchResult(custom_id="a", document_id="a", success=True, latency_ms=0),
        BatchResult(custom_id="b", document_id="b", success=True,
                    latency_ms=config.SLA_TARGET_P95_SECS * 1000 + 1),
    ]
    job = BatchJob(batch_id="b-1", status="completed", submitted_count=2,
                   completed_count=2, results=results)

    report = SLAAnalyzer().analyze(job)

    assert report.sla_pass_rate == 0.5


# ── Poller gives up eventually ──────────────────────────────────────────────

async def test_poller_raises_after_overall_timeout(monkeypatch):
    sleeps: list[float] = []

    async def fake_sleep(seconds):
        sleeps.append(seconds)

    async def retrieve(batch_id):
        return SimpleNamespace(id=batch_id, status="in_progress")

    monkeypatch.setattr("extraction_pipeline.batch.batch_poller.asyncio.sleep", fake_sleep)
    monkeypatch.setattr(config, "BATCH_POLL_TIMEOUT_SECS", 120)
    client = SimpleNamespace(batches=SimpleNamespace(retrieve=retrieve))

    with pytest.raises(BatchPollTimeoutError):
        await BatchPoller(client).poll("batch-1")

    assert sum(sleeps) <= 120
