"""Review API: decisions are recorded in the audit log, and the document leaves the queues."""
from __future__ import annotations

from fastapi.testclient import TestClient

from extraction_pipeline.review import api


class FakeQueue:
    def __init__(self) -> None:
        self.removed = []

    async def remove(self, route, document_id):
        self.removed.append((route.value, document_id))


class FakeAudit:
    def __init__(self, fail: bool = False) -> None:
        self.reviews = []
        self.fail = fail

    async def log_review(self, document_id, decision, corrections=None, reviewer_id=None):
        if self.fail:
            raise ConnectionError("postgres down")
        self.reviews.append((document_id, decision.value, corrections, reviewer_id))


def test_submit_review_records_decision_and_dequeues(monkeypatch):
    queue, audit = FakeQueue(), FakeAudit()
    monkeypatch.setattr(api, "_queue", queue)
    monkeypatch.setattr(api, "_audit", audit)

    response = TestClient(api.app).post(
        "/review/doc-1",
        json={"decision": "correct", "corrections": {"currency": "EUR"}, "reviewer_id": "r-7"},
    )

    assert response.status_code == 200
    assert audit.reviews == [("doc-1", "correct", {"currency": "EUR"}, "r-7")]
    assert {d for _, d in queue.removed} == {"doc-1"}


def test_unrecorded_review_keeps_document_queued_for_resubmission(monkeypatch):
    """If the decision can't be stored, the document must stay reviewable."""
    queue = FakeQueue()
    monkeypatch.setattr(api, "_queue", queue)
    monkeypatch.setattr(api, "_audit", FakeAudit(fail=True))

    response = TestClient(api.app).post("/review/doc-1", json={"decision": "approve"})

    assert response.status_code == 503
    assert queue.removed == []
