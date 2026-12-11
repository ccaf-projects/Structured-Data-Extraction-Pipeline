"""The review queue must use the configured Redis, not a hard-coded localhost."""
from __future__ import annotations

from extraction_pipeline import config
from extraction_pipeline.review.queue import ReviewQueueManager


def test_queue_manager_defaults_to_configured_redis_url(monkeypatch):
    monkeypatch.setattr(config, "REDIS_URL", "redis://redis:6379/1")

    assert ReviewQueueManager()._redis_url == "redis://redis:6379/1"


def test_review_api_queue_uses_configured_redis_url():
    from extraction_pipeline.review import api

    assert api._queue._redis_url == config.REDIS_URL


def test_explicit_redis_url_still_wins():
    assert ReviewQueueManager("redis://other:6379/2")._redis_url == "redis://other:6379/2"


async def test_remove_drops_every_copy_of_a_document():
    import json

    from extraction_pipeline.schemas.review import ReviewRoute

    class FakeRedis:
        def __init__(self, members):
            self.members = list(members)

        async def zrange(self, key, start, stop, withscores=False):
            return list(self.members)

        async def zrem(self, key, member):
            self.members.remove(member)

    stale = json.dumps({"document_id": "doc-1", "overall_confidence": 0.0}).encode()
    fresh = json.dumps({"document_id": "doc-1", "overall_confidence": 0.5}).encode()
    other = json.dumps({"document_id": "doc-2", "overall_confidence": 0.4}).encode()
    manager = ReviewQueueManager("redis://unused")
    manager._client = FakeRedis([stale, fresh, other])

    await manager.remove(ReviewRoute.human_review, "doc-1")

    assert manager._client.members == [other]
