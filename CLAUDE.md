# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository. AGENTS.md has the same content for other coding agents: keep the two in sync.

## Commands

```bash
pip install -r requirements.txt          # Python 3.11+
cp .env.example .env                     # LLM_PROVIDER + credentials, DATABASE_URL, REDIS_URL

pytest                                   # full suite (pytest.ini: asyncio_mode=auto, -v --tb=short)
pytest extraction_pipeline/tests/test_pipeline.py::test_failed_extraction_goes_to_human_review_instead_of_raising
pytest -k chunk                          # by keyword

python main.py                           # offline demos (--retry-demo, --benchmark); --architecture prints the flow
python main.py --demo | --batch | --file samples/*.txt [--provider openai|anthropic]   # live API calls
python main.py --init-db                 # create Postgres tables

uvicorn extraction_pipeline.review.api:app --reload
```

There's no linter or formatter configured. The tests need no API key, Postgres or Redis. Engines are replaced by `make_mock_engine([...])` from `extraction_pipeline/testing.py` (re-exported by `tests/conftest.py`), which returns each dict in turn, raises any exception it is given, and raises once the list runs out. Storage and queues are replaced by small fake classes in each test. `tests/test_openai_contract.py` and `tests/test_claude_provider.py` drive the real engines with fake SDK clients to check the request shapes each API accepts.

## Architecture

`pipeline.py::ExtractionPipeline` is the entry point: orchestrator → `ConfidenceRouter` → `AuditLogger` (Postgres) → `ReviewQueueManager` (Redis, qa_sample and human_review only). A document that never validates, or whose provider call fails (rate limit, timeout, 5xx, connection), goes to human_review with `error_messages` instead of raising. Configuration errors (authentication, permission, unknown model, listed in `_CONFIGURATION_ERRORS`, plus an exhausted credit balance, matched by error code in `_is_configuration_error`) do raise, since they would fail every document. Documents are always stored under the caller's id: the orchestrator and `process_batch_results` overwrite whatever `document_id` the model echoed back. The storage classes raise their errors, and only the pipeline catches them, turning them into `PipelineResult.warnings` so a Postgres or Redis outage never stops extraction. `process_batch_results` runs batch output through the same `validate_extraction`, routing and persistence (a recovery result replaces the primary one), then writes the SLA report.

**Providers.** `LLM_PROVIDER` or `--provider` selects one. `extraction/factory.py::create_engine` and `batch/factory.py::create_batch_processor` pick the implementation, and nothing after the engine depends on the provider. Engines implement `extraction/base.py::Extractor` (`async extract(...) -> dict`) and raise `ExtractionResponseError` for an unusable reply, which the orchestrator retries as `malformed_json`.
- OpenAI (`openai_engine.py`, `batch/batch_processor.py::BatchProcessor`): a forced `strict=True` call to the `extract_document` tool. Few-shot examples are stored in this format: user, assistant `tool_call`, then a `tool` reply with the same id (the API rejects an unanswered tool call). Batch input is uploaded as JSONL; results come from both `output_file_id` and `error_file_id`.
- Claude (`claude_engine.py`, `batch/claude_batch_processor.py`): Opus 5.5 returns a 400 for a forced `tool_choice`, so it uses structured outputs (`output_config.format`) with `CLAUDE_OUTPUT_SCHEMA`, which is the shared schema minus `minimum`/`maximum` (unsupported there; layers 1–2 still check the ranges). `to_claude_messages` converts the few-shot examples. Single calls opt into server-side refusal fallbacks (beta header plus `fallbacks` in `extra_body`, because the installed SDK has no keyword for it); batch requests must not send `fallbacks`. Refusals and `max_tokens` cut-offs raise `ExtractionResponseError`.

**The extraction contract is defined in several places, and they must stay in sync.** If you change a field, update all of these, plus the prompt (`extraction/prompts.py`) and the hand-built extraction dicts in `few_shot.py`, `testing.py` and the tests:
- `extraction/tool_schema.py::EXTRACTION_JSON_SCHEMA`: the OpenAI tool parameters, the source of Claude's schema, and validation layer 1. Strict mode needs every property of every object (including `confidence_scores`) listed in `required`, with optional fields as `anyOf [T, null]` and `additionalProperties: false`.
- `schemas/extraction.py`: Pydantic `ExtractedDocument` and `ConfidenceScores` (layer 2).
- `validation/semantic_rules.py`: cross-field rules (layer 3): ISO dates, currency is required with `invoice_total`, `document_type_other_detail` is set if and only if the type is `other`, and every non-null field has a score.
- `validation/orchestrator.py::_MERGE_GROUPS`: the fields the chunk merge handles.
- `storage/audit_log.py` and `storage/db.py::CREATE_TABLES_SQL`, if the field should be persisted. `CREATE_TABLES_SQL` runs on every `--init-db`, so a column added to an existing table also needs an `ALTER TABLE ... ADD COLUMN IF NOT EXISTS`, as `error_messages` has.

**Retry loop (`validation/orchestrator.py`).** This runs up to `MAX_RETRIES` attempts. Each attempt extracts once, or once per chunk followed by `_merge_extractions`, and then `validate_extraction` runs the three layers. `_classify_failure` treats `missing_required_field` (a required key omitted) as non-resolvable and raises `NonResolvableExtractionError` immediately. Every other failure feeds its messages into the next attempt through `RETRY_PROMPT_TEMPLATE`. Running out of attempts raises `MaxRetriesExceededError`. Validators return `ValidationResult` and don't raise.

**Chunking.** Text longer than `MAX_TOKENS_PER_CHUNK * 4` characters is split into chunks that overlap by 200 characters. The chunks are extracted concurrently on every attempt, so no request ever carries more than one chunk. The merge keeps the most confident chunk's value per field group (`invoice_total` with `currency`, `document_type` with its detail), takes the union of citations, and sets `overall` with `compute_overall`.

**Few-shot.** `FewShotLibrary` picks 2 examples by matching whole-word keywords against the first 500 characters of the document. When nothing matches, it uses the generic narrative and table examples.

**Routing.** The model's self-reported `overall` is discarded. `validate_extraction` replaces it with `compute_overall`: the minimum of the non-null `CRITICAL_FIELDS` scores, or of all field scores if no critical field is scored. `overall` ≥ 0.90 is auto_approve, ≥ 0.65 is qa_sample, and anything lower is human_review. Any scored field below 0.65, critical or not, moves an auto_approve document to qa_sample. Each critical field needs its own score in `ConfidenceScores`, which is why `document_type` has one.

**Review delivery.** A document that needs review is never just dropped. `ExtractionPipeline._enqueue` stamps the item with `queued_at` and retries the Redis write `QUEUE_WRITE_ATTEMPTS` times with exponential backoff. If Redis stays down, it parks the item in the Postgres `pending_reviews` table. `redeliver_pending` (in `review/queue.py`) moves parked items into Redis: each batch run calls it first, and so does every queue read in the review API. `PipelineResult.review_delivery` is `not_needed`, `queued`, `pending` or `failed`; `failed` means neither store could be reached. A document has at most one queue entry: `enqueue` replaces older entries in either queue, but never a newer one. Queue reads skip corrupt entries, a count below 1 returns nothing, and Redis being down gives a 503. Once a review is recorded, the submit call succeeds even if removing the document from the queue fails; it returns `warnings` instead, so the decision isn't recorded twice. Empty document text goes to human_review without a model call, and an empty `document_id` raises `ValueError`. In a batch, an unexpected error on one document routes that document to human_review as `internal_error`, and the rest of the batch carries on. A failure in the SLA analysis is logged and doesn't lose the results.

**Calibration.** `routing/calibration.py`, served at `GET /analytics/calibration`, joins each document's latest review decision to the field scores of the extraction that was reviewed. It reports accuracy per confidence bucket and per field, plus the expected calibration error, and suggests the lowest auto-approve threshold at which critical-field scores reached `CALIBRATION_TARGET_ACCURACY` on at least `CALIBRATION_MIN_SAMPLES` samples. "approve" marks every field correct, "reject" marks every field wrong, and "correct" marks wrong only the fields named in `corrections`. Auto-approved documents are never reviewed, so that band stays thin unless some are QA-sampled. Rows it can't use are left out and counted in `skipped_rows`: a score outside [0, 1], an unknown decision, or unreadable corrections. `?since_days=N` limits the report to recent reviews. To keep the review data clean, `ReviewSubmitRequest` rejects with 422 a "correct" that has no corrections, an "approve" that has corrections, and corrections that name a field that doesn't exist. `log_review` stores `extraction_run_id`, which is the document's latest successful run.

**Batches (`batch/`).** `BaseBatchProcessor` holds the shared submit → poll → `recover_failed` (resubmit once) flow. `BatchPoller` takes a provider's `retrieve` and `is_terminal` and raises `BatchPollTimeoutError` after `BATCH_POLL_TIMEOUT_SECS`. Any submitted `custom_id` without a result counts as failed. Latency comes from timestamps: OpenAI uses batch `created_at` → response `created`; Claude uses batch `created_at` → `ended_at`, because it reports no per-request timing. `SLAAnalyzer` (pandas) computes P50/P95/P99, throughput and pass rate against `SLA_TARGET_P95_SECS`.

**Review API (`review/api.py`).** It serves the queues lowest confidence first. `POST /review/{id}` writes the decision to `review_decisions`, then removes every copy of the document from both queues. If the decision can't be written, it returns 503 and leaves the document queued, so no decision is lost. `/analytics/dashboard` is still a stub that returns zeros.

Thresholds and limits are constants in `config.py`. The environment supplies only the provider, credentials, model names, Claude effort, and the DB/Redis URLs.
