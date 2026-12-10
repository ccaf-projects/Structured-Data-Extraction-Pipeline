"""Async batch status poller with exponential backoff."""
from __future__ import annotations

import asyncio
from typing import Optional

import openai

from extraction_pipeline import config


class BatchPollTimeoutError(Exception):
    def __init__(self, batch_id: str, waited_secs: float, last_status: str) -> None:
        self.batch_id = batch_id
        self.last_status = last_status
        super().__init__(
            f"Batch '{batch_id}' still '{last_status}' after polling for {waited_secs:.0f}s"
        )


class BatchPoller:
    def __init__(self, client: Optional[openai.AsyncOpenAI] = None) -> None:
        self._client = client or openai.AsyncOpenAI(api_key=config.OPENAI_API_KEY)

    async def poll(self, batch_id: str) -> object:
        """
        Poll until the batch reaches a terminal state and return it. Raises
        BatchPollTimeoutError after config.BATCH_POLL_TIMEOUT_SECS of waiting.
        """
        interval = config.BATCH_POLL_INTERVAL_SECS
        terminal_statuses = {"completed", "failed", "cancelled", "expired"}
        waited = 0.0

        while True:
            batch = await self._client.batches.retrieve(batch_id)
            if batch.status in terminal_statuses:
                return batch
            remaining = config.BATCH_POLL_TIMEOUT_SECS - waited
            if remaining <= 0:
                raise BatchPollTimeoutError(batch_id, waited, batch.status)
            sleep_for = min(interval, remaining)
            await asyncio.sleep(sleep_for)
            waited += sleep_for
            interval = min(interval * 1.5, config.BATCH_POLL_MAX_SECS)
