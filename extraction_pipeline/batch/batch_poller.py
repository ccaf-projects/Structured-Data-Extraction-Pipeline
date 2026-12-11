"""Async batch status poller with exponential backoff."""
from __future__ import annotations

import asyncio
from typing import Any, Awaitable, Callable, Optional

import openai

from extraction_pipeline import config


class BatchPollTimeoutError(Exception):
    def __init__(self, batch_id: str, waited_secs: float, last_status: str) -> None:
        self.batch_id = batch_id
        self.last_status = last_status
        super().__init__(
            f"Batch '{batch_id}' still '{last_status}' after polling for {waited_secs:.0f}s"
        )


_OPENAI_TERMINAL = {"completed", "failed", "cancelled", "expired"}


class BatchPoller:
    """
    Polls a batch with exponential backoff. Defaults to the OpenAI Batch API;
    pass `retrieve` and `is_terminal` to poll another provider's batches.
    """

    def __init__(
        self,
        client: Optional[openai.AsyncOpenAI] = None,
        retrieve: Optional[Callable[[str], Awaitable[Any]]] = None,
        is_terminal: Optional[Callable[[Any], bool]] = None,
    ) -> None:
        if retrieve is None:
            client = client or openai.AsyncOpenAI(api_key=config.OPENAI_API_KEY)
            retrieve = client.batches.retrieve
        self._retrieve = retrieve
        self._is_terminal = is_terminal or (lambda batch: batch.status in _OPENAI_TERMINAL)

    async def poll(self, batch_id: str) -> object:
        """
        Poll until the batch reaches a terminal state and return it. Raises
        BatchPollTimeoutError after config.BATCH_POLL_TIMEOUT_SECS of waiting.
        """
        interval = config.BATCH_POLL_INTERVAL_SECS
        waited = 0.0

        while True:
            batch = await self._retrieve(batch_id)
            if self._is_terminal(batch):
                return batch
            remaining = config.BATCH_POLL_TIMEOUT_SECS - waited
            if remaining <= 0:
                status = getattr(batch, "status", None) or getattr(batch, "processing_status", "?")
                raise BatchPollTimeoutError(batch_id, waited, status)
            sleep_for = min(interval, remaining)
            await asyncio.sleep(sleep_for)
            waited += sleep_for
            interval = min(interval * 1.5, config.BATCH_POLL_MAX_SECS)
