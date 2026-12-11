"""
BatchProcessor — submits document batches via the OpenAI Batch API, polls for
completion, and recovers failed requests by custom_id.

The Batch API takes its requests as an uploaded JSONL file (purpose="batch").
Results come back split across output_file_id (requests that got a response,
including non-200 ones) and error_file_id (requests that errored). Requests in
neither file (expired or failed batches) are treated as failed so they are retried.
"""
from __future__ import annotations

import json
from typing import Optional

import openai

from extraction_pipeline import config
from extraction_pipeline.batch.batch_poller import BatchPoller
from extraction_pipeline.extraction.openai_engine import (
    OpenAIExtractionEngine,
    ExtractionResponseError,
    parse_tool_arguments,
)
from extraction_pipeline.extraction.few_shot import FewShotLibrary
from extraction_pipeline.schemas.batch import BatchJob, BatchRequest, BatchResult

_ENDPOINT = "/v1/chat/completions"
_BATCH_END_FIELDS = ("completed_at", "finalizing_at", "failed_at", "expired_at", "cancelled_at")


def _timestamp(value) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _latency_ms(batch, response_body: dict) -> int:
    """
    Time from batch submission to this request's response. The Batch API doesn't
    report per-request latency, so use the response's `created` timestamp, falling
    back to when the batch finished.
    """
    start = _timestamp(getattr(batch, "created_at", None))
    end = _timestamp(response_body.get("created"))
    if end is None:
        end = next(
            (t for t in (_timestamp(getattr(batch, f, None)) for f in _BATCH_END_FIELDS) if t),
            None,
        )
    if start is None or end is None or end < start:
        return 0
    return int((end - start) * 1000)


def _parse_entry(entry: dict, batch) -> BatchResult:
    custom_id = entry.get("custom_id", "unknown")

    def failed(message: str, error_type: str) -> BatchResult:
        return BatchResult(
            custom_id=custom_id,
            document_id=custom_id,
            success=False,
            error_message=message,
            error_type=error_type,
        )

    error = entry.get("error")
    if error:
        code = error.get("code", "unknown") if isinstance(error, dict) else "unknown"
        return failed(str(error), code or "unknown")

    response = entry.get("response") or {}
    status_code = response.get("status_code")
    body = response.get("body") or {}
    if status_code is not None and status_code != 200:
        return failed(f"HTTP {status_code}: {body.get('error', body)}", f"http_{status_code}")

    choices = body.get("choices") or []
    if not choices:
        return failed("No choices in response", "empty_response")

    tool_calls = (choices[0].get("message") or {}).get("tool_calls") or []
    if not tool_calls:
        return failed("No tool_calls in response", "no_tool_call")

    try:
        extracted = parse_tool_arguments(tool_calls)
    except ExtractionResponseError as exc:
        return failed(str(exc), "malformed_response")

    return BatchResult(
        custom_id=custom_id,
        document_id=custom_id,
        success=True,
        extracted_data=extracted,
        latency_ms=_latency_ms(batch, body),
    )


class BaseBatchProcessor:
    """Provider-neutral recovery flow; subclasses implement submit and poll."""

    async def submit_batch(self, documents: list[BatchRequest]) -> str:
        raise NotImplementedError

    async def poll_until_complete(self, batch_id: str) -> BatchJob:
        raise NotImplementedError

    async def recover_failed(
        self,
        failed_custom_ids: list[str],
        original_documents: dict[str, BatchRequest],
    ) -> Optional[str]:
        """Re-submit failed jobs as a new mini-batch. Returns new batch_id or None."""
        if not failed_custom_ids:
            return None
        failed_docs = [
            original_documents[cid]
            for cid in failed_custom_ids
            if cid in original_documents
        ]
        if not failed_docs:
            return None
        return await self.submit_batch(failed_docs)

    async def process_batch(
        self, documents: list[BatchRequest]
    ) -> tuple[BatchJob, Optional[BatchJob]]:
        """
        Full pipeline: submit → poll → recover failed.
        Returns (primary_job, recovery_job | None).
        """
        batch_id = await self.submit_batch(documents)
        job = await self.poll_until_complete(batch_id)

        recovery_job: Optional[BatchJob] = None
        if job.failed_custom_ids:
            doc_map = {d.custom_id: d for d in documents}
            recovery_batch_id = await self.recover_failed(job.failed_custom_ids, doc_map)
            if recovery_batch_id:
                job.recovery_batch_id = recovery_batch_id
                recovery_job = await self.poll_until_complete(recovery_batch_id)

        return job, recovery_job


class BatchProcessor(BaseBatchProcessor):
    """OpenAI Batch API implementation."""

    def __init__(
        self,
        client: Optional[openai.AsyncOpenAI] = None,
        engine: Optional[OpenAIExtractionEngine] = None,
        few_shot_library: Optional[FewShotLibrary] = None,
    ) -> None:
        self._client = client or openai.AsyncOpenAI(api_key=config.OPENAI_API_KEY)
        self._engine = engine or OpenAIExtractionEngine(self._client)
        self._few_shot = few_shot_library or FewShotLibrary()
        self._poller = BatchPoller(self._client)
        self._submitted_ids: dict[str, list[str]] = {}

    async def submit_batch(self, documents: list[BatchRequest]) -> str:
        """Upload the requests as JSONL and create a batch from it. Returns the batch_id."""
        requests = []
        for doc in documents:
            few_shot_msgs = self._few_shot.get_examples(doc.document_text[:500])
            body = self._engine.build_batch_request_body(
                doc.document_id, doc.document_text, few_shot_msgs
            )
            requests.append({
                "custom_id": doc.custom_id,
                "method": "POST",
                "url": _ENDPOINT,
                "body": body,
            })

        jsonl = "\n".join(json.dumps(r) for r in requests).encode("utf-8")
        upload = await self._client.files.create(
            file=("batch_input.jsonl", jsonl),
            purpose="batch",
        )
        batch = await self._client.batches.create(
            input_file_id=upload.id,
            endpoint=_ENDPOINT,
            completion_window="24h",
        )
        self._submitted_ids[batch.id] = [d.custom_id for d in documents]
        return batch.id

    async def poll_until_complete(self, batch_id: str) -> BatchJob:
        """Poll the batch until terminal, then collect a result for every request."""
        batch = await self._poller.poll(batch_id)

        by_id: dict[str, BatchResult] = {}
        for file_id in (batch.output_file_id, getattr(batch, "error_file_id", None)):
            if not isinstance(file_id, str) or not file_id:
                continue
            file_content = await self._client.files.content(file_id)
            for line in file_content.text.splitlines():
                if line.strip():
                    result = _parse_entry(json.loads(line), batch)
                    by_id[result.custom_id] = result

        submitted = self._submitted_ids.get(batch_id, [])
        for custom_id in submitted:
            if custom_id not in by_id:
                by_id[custom_id] = BatchResult(
                    custom_id=custom_id,
                    document_id=custom_id,
                    success=False,
                    error_message=f"No result returned (batch status: {batch.status})",
                    error_type=f"batch_{batch.status}",
                )

        order = {cid: i for i, cid in enumerate(submitted)}
        results = sorted(by_id.values(), key=lambda r: order.get(r.custom_id, len(order)))
        failed_ids = [r.custom_id for r in results if not r.success]

        return BatchJob(
            batch_id=batch_id,
            status=batch.status,
            submitted_count=len(submitted) or len(results),
            completed_count=len(results) - len(failed_ids),
            failed_count=len(failed_ids),
            results=results,
            failed_custom_ids=failed_ids,
        )
