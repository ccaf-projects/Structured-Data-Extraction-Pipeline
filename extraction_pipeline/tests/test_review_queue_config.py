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
