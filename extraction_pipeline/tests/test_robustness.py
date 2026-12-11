"""
Edge cases and downstream delivery: the review queue, parked reviews, the pipeline's
input checks and batch isolation, and the review API's failure modes.
"""
from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from extraction_pipeline import config
from extraction_pipeline.pipeline import ExtractionPipeline
from extraction_pipeline.review import api
from extraction_pipeline.review.queue import ReviewQueueManager, redeliver_pending
from extraction_pipeline.schemas.batch import BatchJob, BatchResult
from extraction_pipeline.schemas.review import ReviewQueueItem, ReviewRoute
from extraction_pipeline.tests.conftest import make_mock_engine, make_raw_extraction
from extraction_pipeline.validation.orchestrator import ValidationRetryOrchestrator


@pytest.fixture(autouse=True)
def _no_backoff(monkeypatch):
    monkeypatch.setattr(config, "QUEUE_RETRY_BACKOFF_SECS", 0.0)


class FakeRedis:
    """Sorted sets: {key: {member: score}}."""

    def __init__(self):
        self.sets: dict[str, dict] = {}

    async def zadd(self, key, mapping):
        self.sets.setdefault(key, {}).update(
            {(m.encode() if isinstance(m, str) else m): s for m, s in mapping.items()}
        )

    async def zrange(self, key, start, stop, withscores=False):
        members = sorted(self.sets.get(key, {}).items(), key=lambda kv: kv[1])
        members = [m for m, _ in members]
        return members[start:] if stop == -1 else members[start:stop + 1]

    async def zrem(self, key, member):
        self.sets.get(key, {}).pop(member, None)

    def ids(self, key):
        return [json.loads(m)["document_id"] for m in self.sets.get(key, {})]


def _queue():
    q = ReviewQueueManager("redis://unused")
    q._client = FakeRedis()
    return q


def _item(doc, route=ReviewRoute.human_review, conf=0.3, at=None):
    return ReviewQueueItem(document_id=doc, route=route, overall_confidence=conf, queued_at=at)


# ── Review queue ─────────────────────────────────────────────────────────────

async def test_enqueue_replaces_earlier_entry_even_across_queues():
    q = _queue()
    await q.enqueue(_item("d1", ReviewRoute.human_review, at="2026-01-01T00:00:00"))
    await q.enqueue(_item("d1", ReviewRoute.qa_sample, conf=0.8, at="2026-01-02T00:00:00"))
    assert q._client.ids("queue:human_review") == []
    assert q._client.ids("queue:qa_sample") == ["d1"]


async def test_older_item_does_not_overwrite_newer():
    q = _queue()
    await q.enqueue(_item("d1", ReviewRoute.qa_sample, at="2026-01-02T00:00:00"))
    assert await q.enqueue(_item("d1", ReviewRoute.human_review, at="2026-01-01T00:00:00")) is False
    assert q._client.ids("queue:qa_sample") == ["d1"]
    assert q._client.ids("queue:human_review") == []


async def test_dequeue_with_nonpositive_count_returns_nothing():
    q = _queue()
    await q.enqueue(_item("d1"))
    assert await q.dequeue_batch(ReviewRoute.human_review, count=0) == []
    assert await q.dequeue_batch(ReviewRoute.human_review, count=-5) == []


async def test_corrupt_entries_are_skipped_not_fatal():
    q = _queue()
    await q.enqueue(_item("good", conf=0.5))
    q._client.sets["queue:human_review"][b"{not json"] = 0.1
    q._client.sets["queue:human_review"][b'{"no": "fields"}'] = 0.2
    items = await q.dequeue_batch(ReviewRoute.human_review)
    assert [i.document_id for i in items] == ["good"]
    await q.remove(ReviewRoute.human_review, "good")  # must not trip on the junk
    assert len(q._client.sets["queue:human_review"]) == 2  # only the junk is left


# ── Parked reviews ───────────────────────────────────────────────────────────

class FakeAudit:
    def __init__(self, fail=False, pending_fail=False):
        self.fail, self.pending_fail = fail, pending_fail
        self.extractions, self.failures, self.pending = [], [], {}
        self._next = 1

    async def log_extraction(self, doc, metrics, route, batch_id=None):
        if self.fail:
            raise ConnectionError("postgres down")
        self.extractions.append((doc.document_id, route))
        return len(self.extractions)

    async def log_field_scores(self, doc, extraction_run_id=None):
        pass

    async def log_failure(self, document_id, route, failure_modes, error_messages,
                          attempt_count=0, batch_id=None):
        if self.fail:
            raise ConnectionError("postgres down")
        self.failures.append((document_id, failure_modes))

    async def save_pending_review(self, item):
        if self.fail or self.pending_fail:
            raise ConnectionError("postgres down")
        self.pending[self._next] = json.dumps(item.model_dump())
        self._next += 1

    async def pending_reviews(self, limit=100):
        if self.fail:
            raise ConnectionError("postgres down")
        return sorted(self.pending.items())[:limit]

    async def delete_pending_review(self, row_id):
        self.pending.pop(row_id, None)


class DownQueue:
    def __init__(self):
        self.calls = 0

    async def enqueue(self, item):
        self.calls += 1
        raise ConnectionError("redis down")


async def test_redeliver_moves_parked_items_and_drops_junk():
    audit, q = FakeAudit(), _queue()
    await audit.save_pending_review(_item("d1"))
    audit.pending[99] = "{broken"
    assert await redeliver_pending(audit, q) == 1
    assert audit.pending == {}
    assert q._client.ids("queue:human_review") == ["d1"]


async def test_redeliver_keeps_rows_when_redis_still_down():
    audit = FakeAudit()
    await audit.save_pending_review(_item("d1"))
    with pytest.raises(ConnectionError):
        await redeliver_pending(audit, DownQueue())
    assert len(audit.pending) == 1


# ── Pipeline ─────────────────────────────────────────────────────────────────

class Analytics:
    def __init__(self, fail=False):
        self.reports, self.fail = [], fail

    async def write_sla_report(self, report, window="batch"):
        if self.fail:
            raise ConnectionError("postgres down")
        self.reports.append(report)


def _pipeline(replies=(), audit=None, queue=None, analytics=None):
    audit, queue = audit or FakeAudit(), queue or _queue()
    orch = ValidationRetryOrchestrator(engine=make_mock_engine(list(replies)))
    return ExtractionPipeline(orchestrator=orch, audit_logger=audit, review_queue=queue,
                              analytics=analytics or Analytics()), audit, queue


async def test_empty_document_goes_to_human_review_without_a_model_call():
    pipeline, audit, queue = _pipeline(replies=[])  # engine raises if called
    result = await pipeline.process("d1", "   \n ")
    assert result.route == ReviewRoute.human_review
    assert audit.failures == [("d1", ["empty_document"])]
    assert result.review_delivery == "queued"


@pytest.mark.parametrize("bad_id", ["", "   ", None])
async def test_missing_document_id_is_a_caller_error(bad_id):
    pipeline, _, _ = _pipeline()
    with pytest.raises(ValueError):
        await pipeline.process(bad_id, "text")


async def test_redis_down_parks_review_in_postgres_after_retries():
    queue = DownQueue()
    raw = make_raw_extraction(document_id="d1", overall_confidence=0.40, total_conf=0.40, doc_type_conf=0.40)
    pipeline, audit, _ = _pipeline([raw], queue=queue)
    result = await pipeline.process("d1", "Invoice Total: USD 10.00")
    assert result.review_delivery == "pending"
    assert queue.calls == config.QUEUE_WRITE_ATTEMPTS
    assert len(audit.pending) == 1
    assert any("review queue" in w for w in result.warnings)


async def test_both_stores_down_is_reported_as_failed_delivery():
    pipeline, _, _ = _pipeline(queue=DownQueue(), audit=FakeAudit(fail=True))
    result = await pipeline.process("d1", "")
    assert result.review_delivery == "failed"
    assert any("no review queue" in w for w in result.warnings)


async def test_auto_approved_document_needs_no_delivery():
    pipeline, _, _ = _pipeline([make_raw_extraction(document_id="d1")])
    result = await pipeline.process("d1", "Invoice Total: USD 4,592.50")
    assert result.route == ReviewRoute.auto_approve and result.review_delivery == "not_needed"


def _batch(*results):
    return BatchJob(batch_id="b1", status="completed", submitted_count=len(results),
                    results=list(results))


def _ok(doc_id, data):
    return BatchResult(custom_id=doc_id, document_id=doc_id, success=True,
                       extracted_data=data, latency_ms=100)


async def test_one_bad_batch_result_does_not_stop_the_rest(monkeypatch):
    pipeline, audit, queue = _pipeline()
    real_route = pipeline._router.route

    def flaky(doc):
        if doc.document_id == "boom":
            raise RuntimeError("router bug")
        return real_route(doc)

    monkeypatch.setattr(pipeline._router, "route", flaky)
    job = _batch(_ok("boom", make_raw_extraction(document_id="boom")),
                 _ok("fine", make_raw_extraction(document_id="fine")))
    results = await pipeline.process_batch_results(job)

    by_id = {r.document_id: r for r in results}
    assert by_id["boom"].route == ReviewRoute.human_review
    assert "RuntimeError: router bug" in by_id["boom"].error_messages[0]
    assert by_id["fine"].route == ReviewRoute.auto_approve


async def test_sla_failure_does_not_lose_batch_results(monkeypatch):
    from extraction_pipeline import pipeline as pipeline_module

    class Broken:
        def analyze(self, *a):
            raise ValueError("no latencies")

    monkeypatch.setattr(pipeline_module, "SLAAnalyzer", Broken)
    pipeline, _, _ = _pipeline()
    results = await pipeline.process_batch_results(_batch(_ok("d1", make_raw_extraction(document_id="d1"))))
    assert [r.document_id for r in results] == ["d1"]


async def test_batch_run_redelivers_parked_reviews_first():
    pipeline, audit, queue = _pipeline()
    await audit.save_pending_review(_item("parked"))
    await pipeline.process_batch_results(_batch())
    assert audit.pending == {}
    assert queue._client.ids("queue:human_review") == ["parked"]


# ── Review API ───────────────────────────────────────────────────────────────

class ApiQueue:
    def __init__(self, read_fail=False, remove_fail=False):
        self.read_fail, self.remove_fail, self.enqueued = read_fail, remove_fail, []

    async def enqueue(self, item):
        self.enqueued.append(item.document_id)

    async def dequeue_batch(self, route, count=20):
        if self.read_fail:
            raise ConnectionError("redis down")
        return [_item(d) for d in self.enqueued][:count]

    async def remove(self, route, document_id):
        if self.remove_fail:
            raise ConnectionError("redis down")


class ApiAudit(FakeAudit):
    async def log_review(self, *a, **k):
        pass


def test_queue_limit_is_validated(monkeypatch):
    monkeypatch.setattr(api, "_queue", ApiQueue())
    monkeypatch.setattr(api, "_audit", ApiAudit())
    client = TestClient(api.app)
    assert client.get("/queue/human-review?limit=0").status_code == 422
    assert client.get("/queue/qa-sample?limit=1000").status_code == 422


def test_queue_read_redelivers_parked_items(monkeypatch):
    queue, audit = ApiQueue(), ApiAudit()
    audit.pending[1] = json.dumps(_item("parked").model_dump())
    monkeypatch.setattr(api, "_queue", queue)
    monkeypatch.setattr(api, "_audit", audit)
    body = TestClient(api.app).get("/queue/human-review").json()
    assert [i["document_id"] for i in body] == ["parked"]


def test_queue_read_survives_postgres_down(monkeypatch):
    monkeypatch.setattr(api, "_queue", ApiQueue())
    monkeypatch.setattr(api, "_audit", ApiAudit(fail=True))
    assert TestClient(api.app).get("/queue/human-review").status_code == 200


def test_redis_down_on_read_is_503(monkeypatch):
    monkeypatch.setattr(api, "_queue", ApiQueue(read_fail=True))
    monkeypatch.setattr(api, "_audit", ApiAudit())
    assert TestClient(api.app).get("/queue/qa-sample").status_code == 503


def test_recorded_review_succeeds_even_if_queue_cleanup_fails(monkeypatch):
    monkeypatch.setattr(api, "_queue", ApiQueue(remove_fail=True))
    monkeypatch.setattr(api, "_audit", ApiAudit())
    response = TestClient(api.app).post("/review/d1", json={"decision": "approve"})
    assert response.status_code == 200
    assert len(response.json()["warnings"]) == 2
