"""
ClaudeBatchProcessor — the batch path on the Anthropic Message Batches API.

Requests go inline to messages.batches.create; the batch is done when its
processing_status is "ended"; results stream back per custom_id, in any order,
as succeeded / errored / canceled / expired. A submitted custom_id with no
result is treated as failed so recovery resubmits it.
"""
from __future__ import annotations

from typing import Optional

import anthropic

from extraction_pipeline.batch.batch_poller import BatchPoller
from extraction_pipeline.batch.batch_processor import BaseBatchProcessor
from extraction_pipeline.extraction.claude_engine import (
    ClaudeExtractionEngine,
    parse_claude_message,
)
from extraction_pipeline.extraction.engine import ExtractionResponseError
from extraction_pipeline.extraction.few_shot import FewShotLibrary
from extraction_pipeline.schemas.batch import BatchJob, BatchRequest, BatchResult


def _batch_latency_ms(batch) -> int:
    """
    The Batches API reports no per-request timing, so every result in the batch
    gets the batch's own turnaround: created_at → ended_at.
    """
    created, ended = getattr(batch, "created_at", None), getattr(batch, "ended_at", None)
    if created is None or ended is None:
        return 0
    return max(0, int((ended - created).total_seconds() * 1000))


def _to_result(entry, latency_ms: int) -> BatchResult:
    custom_id = entry.custom_id
    outcome = entry.result

    def failed(message: str, error_type: str) -> BatchResult:
        return BatchResult(
            custom_id=custom_id,
            document_id=custom_id,
            success=False,
            error_message=message,
            error_type=error_type,
        )

    if outcome.type == "errored":
        error = outcome.error.error
        return failed(getattr(error, "message", str(error)), error.type)
    if outcome.type != "succeeded":  # canceled / expired
        return failed(f"Request {outcome.type}", outcome.type)

    try:
        extracted = parse_claude_message(outcome.message)
    except ExtractionResponseError as exc:
        return failed(str(exc), "malformed_response")

    return BatchResult(
        custom_id=custom_id,
        document_id=custom_id,
        success=True,
        extracted_data=extracted,
        latency_ms=latency_ms,
    )


class ClaudeBatchProcessor(BaseBatchProcessor):
    """Anthropic Message Batches API implementation."""

    def __init__(
        self,
        client: Optional[anthropic.AsyncAnthropic] = None,
        engine: Optional[ClaudeExtractionEngine] = None,
        few_shot_library: Optional[FewShotLibrary] = None,
    ) -> None:
        self._client = client or anthropic.AsyncAnthropic()
        self._engine = engine or ClaudeExtractionEngine(self._client)
        self._few_shot = few_shot_library or FewShotLibrary()
        self._poller = BatchPoller(
            retrieve=self._client.messages.batches.retrieve,
            is_terminal=lambda batch: batch.processing_status == "ended",
        )
        self._submitted_ids: dict[str, list[str]] = {}

    async def submit_batch(self, documents: list[BatchRequest]) -> str:
        requests = [
            {
                "custom_id": doc.custom_id,
                "params": self._engine.build_batch_request_params(
                    doc.document_id,
                    doc.document_text,
                    self._few_shot.get_examples(doc.document_text[:500]),
                ),
            }
            for doc in documents
        ]
        batch = await self._client.messages.batches.create(requests=requests)
        self._submitted_ids[batch.id] = [d.custom_id for d in documents]
        return batch.id

    async def poll_until_complete(self, batch_id: str) -> BatchJob:
        batch = await self._poller.poll(batch_id)
        latency = _batch_latency_ms(batch)

        by_id: dict[str, BatchResult] = {}
        async for entry in await self._client.messages.batches.results(batch_id):
            result = _to_result(entry, latency)
            by_id[result.custom_id] = result

        submitted = self._submitted_ids.get(batch_id, [])
        for custom_id in submitted:
            if custom_id not in by_id:
                by_id[custom_id] = BatchResult(
                    custom_id=custom_id,
                    document_id=custom_id,
                    success=False,
                    error_message="No result returned for this request",
                    error_type="missing_result",
                )

        order = {cid: i for i, cid in enumerate(submitted)}
        results = sorted(by_id.values(), key=lambda r: order.get(r.custom_id, len(order)))
        failed_ids = [r.custom_id for r in results if not r.success]

        return BatchJob(
            batch_id=batch_id,
            status=batch.processing_status,
            submitted_count=len(submitted) or len(results),
            completed_count=len(results) - len(failed_ids),
            failed_count=len(failed_ids),
            results=results,
            failed_custom_ids=failed_ids,
        )
