"""
ExtractionPipeline: extract → route → persist, for single documents and batch results.
Storage and queue are fakes, so no Postgres or Redis is needed.
"""
from __future__ import annotations

import pytest

from extraction_pipeline.pipeline import ExtractionPipeline
from extraction_pipeline.schemas.batch import BatchJob, BatchResult
from extraction_pipeline.schemas.review import ReviewRoute
from extraction_pipeline.tests.conftest import make_mock_engine, make_raw_extraction
from extraction_pipeline.validation.orchestrator import ValidationRetryOrchestrator


class FakeAudit:
    def __init__(self, fail: bool = False) -> None:
        self.extractions: list[dict] = []
        self.field_scores: list[tuple] = []
        self.failures: list[dict] = []
        self.fail = fail

    async def log_extraction(self, doc, metrics, route, batch_id=None):
        if self.fail:
            raise ConnectionError("postgres down")
        self.extractions.append({"doc": doc, "metrics": metrics, "route": route, "batch_id": batch_id})
        return len(self.extractions)

    async def log_field_scores(self, doc, extraction_run_id=None):
        self.field_scores.append((doc.document_id, extraction_run_id))

    async def log_failure(self, document_id, route, failure_modes, error_messages,
                          attempt_count=0, batch_id=None):
        if self.fail:
            raise ConnectionError("postgres down")
        self.failures.append({"document_id": document_id, "route": route,
                              "failure_modes": failure_modes, "error_messages": error_messages,
                              "attempt_count": attempt_count, "batch_id": batch_id})


class FakeQueue:
    def __init__(self, fail: bool = False) -> None:
        self.items = []
        self.fail = fail

    async def enqueue(self, item):
        if self.fail:
            raise ConnectionError("redis down")
        self.items.append(item)


class FakeAnalytics:
    def __init__(self) -> None:
        self.reports = []

    async def write_sla_report(self, report, window="batch"):
        self.reports.append(report)


def _pipeline(replies, audit=None, queue=None, analytics=None):
    audit, queue, analytics = audit or FakeAudit(), queue or FakeQueue(), analytics or FakeAnalytics()
    orchestrator = ValidationRetryOrchestrator(engine=make_mock_engine(replies))
    pipeline = ExtractionPipeline(orchestrator=orchestrator, audit_logger=audit,
                                  review_queue=queue, analytics=analytics)
    return pipeline, audit, queue, analytics


# ── Single documents ─────────────────────────────────────────────────────────

async def test_confident_document_is_audited_and_not_queued():
    pipeline, audit, queue, _ = _pipeline([make_raw_extraction(document_id="doc-1")])

    result = await pipeline.process("doc-1", "Invoice Total: USD 4,592.50")

    assert result.success and result.route == ReviewRoute.auto_approve
    assert [e["route"] for e in audit.extractions] == ["auto_approve"]
    assert audit.field_scores == [("doc-1", 1)]
    assert queue.items == []
    assert result.warnings == []


async def test_low_confidence_document_is_queued_for_human_review():
    raw = make_raw_extraction(document_id="doc-2", overall_confidence=0.40,
                              total_conf=0.40, date_conf=0.40, doc_type_conf=0.40)
    pipeline, audit, queue, _ = _pipeline([raw])

    result = await pipeline.process("doc-2", "faded scan")

    assert result.route == ReviewRoute.human_review
    assert [i.document_id for i in queue.items] == ["doc-2"]
    assert audit.extractions[0]["route"] == "human_review"


async def test_failed_extraction_goes_to_human_review_instead_of_raising():
    bad = make_raw_extraction(document_id="doc-3", publication_date="March 2024")
    pipeline, audit, queue, _ = _pipeline([bad, bad, bad])

    result = await pipeline.process("doc-3", "text")

    assert not result.success
    assert result.route == ReviewRoute.human_review
    assert any("ISO 8601" in m for m in result.error_messages)
    [item] = queue.items
    assert item.document_id == "doc-3" and item.error_messages == result.error_messages
    assert audit.failures[0]["document_id"] == "doc-3"


async def test_storage_outage_is_reported_not_raised():
    raw = make_raw_extraction(document_id="doc-4", overall_confidence=0.40,
                              total_conf=0.40, date_conf=0.40, doc_type_conf=0.40)
    pipeline, *_ = _pipeline([raw], audit=FakeAudit(fail=True), queue=FakeQueue(fail=True))

    result = await pipeline.process("doc-4", "text")

    assert result.success
    assert any("audit" in w for w in result.warnings)
    assert any("queue" in w for w in result.warnings)


# ── Batch results ────────────────────────────────────────────────────────────

def _ok(cid, **kw):
    return BatchResult(custom_id=cid, document_id=cid, success=True, latency_ms=1000,
                       extracted_data=make_raw_extraction(document_id=cid, **kw))


def _failed(cid):
    return BatchResult(custom_id=cid, document_id=cid, success=False, error_type="expired",
                       error_message="Request expired")


async def test_batch_results_are_validated_routed_and_reported():
    job = BatchJob(batch_id="b-1", status="completed", submitted_count=3, results=[
        _ok("doc-1"),
        _ok("doc-2", publication_date="March 2024"),  # fails semantic validation
        _failed("doc-3"),
    ])
    recovery = BatchJob(batch_id="b-2", status="completed", submitted_count=1,
                        results=[_ok("doc-3")])
    pipeline, audit, queue, analytics = _pipeline([])

    results = await pipeline.process_batch_results(job, recovery)

    routes = {r.document_id: r.route for r in results}
    assert routes == {"doc-1": ReviewRoute.auto_approve,
                      "doc-2": ReviewRoute.human_review,
                      "doc-3": ReviewRoute.auto_approve}  # recovery result wins
    assert [i.document_id for i in queue.items] == ["doc-2"]
    assert {e["batch_id"] for e in audit.extractions} == {"b-1", "b-2"}
    assert len(analytics.reports) == 1 and analytics.reports[0].batch_id == "b-1"


async def test_batch_request_that_never_succeeded_goes_to_human_review():
    job = BatchJob(batch_id="b-1", status="expired", submitted_count=1, results=[_failed("doc-9")])
    pipeline, audit, queue, _ = _pipeline([])

    [result] = await pipeline.process_batch_results(job)

    assert result.route == ReviewRoute.human_review and not result.success
    assert queue.items[0].error_messages == ["Request expired"]
    assert audit.failures[0]["batch_id"] == "b-1"


# ── Schema setup ─────────────────────────────────────────────────────────────

async def test_init_schema_creates_tables():
    from extraction_pipeline.storage.db import CREATE_TABLES_SQL, init_schema

    executed = []

    class Pool:
        async def execute(self, sql):
            executed.append(sql)

    await init_schema(Pool())
    assert executed == [CREATE_TABLES_SQL]


# ── Review fixes ─────────────────────────────────────────────────────────────

async def test_provider_error_sends_document_to_human_review():
    """A rate limit / timeout / 5xx for one document must not stop the run."""
    pipeline, audit, queue, _ = _pipeline([TimeoutError("upstream timed out")])

    result = await pipeline.process("doc-5", "text")

    assert not result.success and result.route == ReviewRoute.human_review
    assert "upstream timed out" in result.error_messages[0]
    assert audit.failures[0]["failure_modes"] == ["provider_error"]
    assert [i.document_id for i in queue.items] == ["doc-5"]


async def test_configuration_error_stops_the_run():
    """A bad API key fails every document: raise instead of flooding the review queue."""
    import httpx
    import openai

    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    auth_error = openai.AuthenticationError(
        "bad key", response=httpx.Response(401, request=request), body=None)
    pipeline, audit, queue, _ = _pipeline([auth_error])

    with pytest.raises(openai.AuthenticationError):
        await pipeline.process("doc-6", "text")
    assert queue.items == [] and audit.failures == []


def _openai_rate_limit(body):
    import httpx
    import openai

    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    return openai.RateLimitError(
        "429", response=httpx.Response(429, request=request), body=body)


async def test_exhausted_credits_stop_the_run():
    """An empty balance is a 429 too, but it fails every document: raise, don't queue."""
    import openai

    out_of_credits = _openai_rate_limit({
        "message": "You have no credits remaining.",
        "type": "insufficient_quota", "code": "credit_balance_exhausted",
    })
    pipeline, audit, queue, _ = _pipeline([out_of_credits])

    with pytest.raises(openai.RateLimitError):
        await pipeline.process("doc-6b", "text")
    assert queue.items == [] and audit.failures == []


async def test_ordinary_rate_limit_goes_to_human_review():
    rate_limited = _openai_rate_limit({
        "message": "Rate limit reached.", "type": "requests", "code": "rate_limit_exceeded",
    })
    pipeline, audit, queue, _ = _pipeline([rate_limited])

    result = await pipeline.process("doc-6c", "text")

    assert result.route == ReviewRoute.human_review
    assert audit.failures[0]["failure_modes"] == ["provider_error"]


async def test_non_resolvable_failure_logs_the_attempt_it_happened_on():
    format_error = make_raw_extraction(document_id="doc-7", publication_date="March 2024")
    missing_key = make_raw_extraction(document_id="doc-7")
    del missing_key["document_type"]
    pipeline, audit, _, _ = _pipeline([format_error, missing_key])

    await pipeline.process("doc-7", "text")

    assert audit.failures[0]["attempt_count"] == 2


async def test_document_is_stored_under_the_submitted_id():
    """The model may echo a different document_id; the caller's id is authoritative."""
    pipeline, audit, queue, _ = _pipeline([
        make_raw_extraction(document_id="INV-102", overall_confidence=0.40,
                            total_conf=0.40, date_conf=0.40, doc_type_conf=0.40),
    ])

    result = await pipeline.process("doc-8", "text")

    assert result.document.document_id == "doc-8"
    assert audit.extractions[0]["doc"].document_id == "doc-8"
    assert queue.items[0].document_id == "doc-8"


async def test_batch_document_is_stored_under_the_request_id():
    result = BatchResult(custom_id="batch-doc-2", document_id="batch-doc-2", success=True,
                         latency_ms=1000, extracted_data=make_raw_extraction(document_id="INV-102"))
    job = BatchJob(batch_id="b-1", status="completed", submitted_count=1, results=[result])
    pipeline, audit, _, _ = _pipeline([])

    [processed] = await pipeline.process_batch_results(job)

    assert processed.document.document_id == "batch-doc-2"
    assert audit.extractions[0]["doc"].document_id == "batch-doc-2"


async def test_failure_messages_are_written_to_the_audit_log():
    from extraction_pipeline.storage.audit_log import AuditLogger
    from extraction_pipeline.storage.db import CREATE_TABLES_SQL

    calls = []

    class Pool:
        async def execute(self, sql, *args):
            calls.append((sql, args))

    await AuditLogger(Pool()).log_failure(
        "doc-1", "human_review", ["semantic_rule"],
        ["publication_date 'March 2024' must be ISO 8601"], attempt_count=3)

    sql, args = calls[0]
    assert "error_messages" in sql
    assert ["publication_date 'March 2024' must be ISO 8601"] in args
    assert "ADD COLUMN IF NOT EXISTS error_messages" in CREATE_TABLES_SQL
