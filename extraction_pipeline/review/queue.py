"""
Redis-backed review queue using sorted sets.
Score = overall_confidence (ascending = lowest confidence reviewed first).

A document has at most one entry across both queues: enqueue replaces any earlier
entry for the same document_id (a re-run, or a route that changed), unless that entry
is newer, so a late redelivery can't overwrite a fresher result. Entries that can't
be parsed are skipped and logged rather than breaking the queue for everyone.
"""
from __future__ import annotations

import json
import logging
from typing import Optional

from extraction_pipeline import config
from extraction_pipeline.schemas.review import ReviewQueueItem, ReviewRoute

try:
    import redis.asyncio as redis_asyncio
    _REDIS_AVAILABLE = True
except ImportError:
    _REDIS_AVAILABLE = False

logger = logging.getLogger(__name__)

_QUEUE_KEYS = {
    ReviewRoute.human_review: "queue:human_review",
    ReviewRoute.qa_sample: "queue:qa_sample",
}


def _parse(member) -> Optional[dict]:
    try:
        data = json.loads(member)
    except (TypeError, ValueError):
        return None
    return data if isinstance(data, dict) else None


class ReviewQueueManager:
    def __init__(self, redis_url: Optional[str] = None) -> None:
        self._redis_url = redis_url or config.REDIS_URL
        self._client: Optional[object] = None

    async def _get_client(self):
        if self._client is None:
            if not _REDIS_AVAILABLE:
                raise RuntimeError("redis package not installed. Run: pip install redis")
            self._client = redis_asyncio.from_url(self._redis_url)
        return self._client

    async def _entries(self, key: str, document_id: str) -> list[tuple[bytes, dict]]:
        client = await self._get_client()
        found = []
        for member in await client.zrange(key, 0, -1):
            data = _parse(member)
            if data is not None and data.get("document_id") == document_id:
                found.append((member, data))
        return found

    async def enqueue(self, item: ReviewQueueItem) -> bool:
        """
        Queue item, replacing older entries for the same document in either queue.
        Returns False (and changes nothing) when a newer entry is already queued.
        """
        key = _QUEUE_KEYS.get(item.route)
        if key is None:
            return False  # auto_approve doesn't queue; an earlier entry is left alone
        client = await self._get_client()
        existing = [(k, m, d) for k in _QUEUE_KEYS.values() for m, d in await self._entries(k, item.document_id)]
        if item.queued_at and any((d.get("queued_at") or "") > item.queued_at for _, _, d in existing):
            return False
        for old_key, member, _ in existing:
            await client.zrem(old_key, member)
        await client.zadd(key, {json.dumps(item.model_dump()): item.overall_confidence})
        return True

    async def dequeue_batch(
        self, route: ReviewRoute, count: int = 20
    ) -> list[ReviewQueueItem]:
        """The `count` lowest-confidence items (Redis treats an end of -1 as "all")."""
        key = _QUEUE_KEYS.get(route)
        if key is None or count < 1:
            return []
        client = await self._get_client()
        items = []
        for member in await client.zrange(key, 0, count - 1, withscores=False):
            data = _parse(member)
            try:
                items.append(ReviewQueueItem(**data))
            except Exception:  # None, or a payload that no longer fits the model
                logger.warning("Skipping unreadable entry in %s: %.200r", key, member)
        return items

    async def remove(self, route: ReviewRoute, document_id: str) -> None:
        key = _QUEUE_KEYS.get(route)
        if key is None:
            return
        client = await self._get_client()
        for member, _ in await self._entries(key, document_id):
            await client.zrem(key, member)  # every copy, e.g. from a re-run


async def redeliver_pending(audit, queue, limit: int = 100) -> int:
    """
    Move review items parked in Postgres (because Redis was down when they were
    routed) into the Redis queues. Each row is deleted only after its enqueue
    succeeds, so a failure part-way leaves the rest for the next call. Returns how
    many were delivered. Unreadable rows are dropped with a warning.
    """
    delivered = 0
    for row_id, payload in await audit.pending_reviews(limit):
        data = _parse(payload) if not isinstance(payload, dict) else payload
        try:
            item = ReviewQueueItem(**data)
        except Exception:
            logger.warning("Dropping unreadable pending review %s: %.200r", row_id, payload)
            await audit.delete_pending_review(row_id)
            continue
        await queue.enqueue(item)
        await audit.delete_pending_review(row_id)
        delivered += 1
    return delivered
