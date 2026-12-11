# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
pip install -r requirements.txt          # Python 3.11+
cp .env.example .env                     # OPENAI_API_KEY, DATABASE_URL, REDIS_URL

pytest                                   # full suite (pytest.ini: asyncio_mode=auto, -v --tb=short)
pytest extraction_pipeline/tests/test_retry_correction.py
pytest extraction_pipeline/tests/test_retry_correction.py::test_name
pytest -k chunk                          # by keyword

python main.py                           # all demos that need no API key
python main.py --retry-demo | --few-shot-compare | --benchmark | --architecture   # offline
python main.py --demo | --batch [--provider openai|anthropic]   # live API calls

uvicorn extraction_pipeline.review.api:app --reload   # review API (needs Redis/Postgres)
```

There's no linter or formatter configured. The tests don't need an API key, Postgres, or Redis. They inject `make_mock_engine([...dicts])` from `tests/conftest.py`, which returns the given dicts from `extract()` in order and raises once they run out. `main.py` imports this mock too, for its offline demos.

## Architecture

**Two LLM providers.** `LLM_PROVIDER` (`openai` by default, or `anthropic`) or `--provider` picks one. `extraction/factory.py::create_engine` and `batch/factory.py::create_batch_processor` return the implementation, and everything downstream (orchestrator, validation, routing) doesn't depend on the provider. Engines share one contract: `async extract(document_id, document_text, few_shot_messages, error_feedback, attempt_number) -> dict`, raising `ExtractionResponseError` for an unusable reply.
- OpenAI (`extraction/engine.py`, `batch/batch_processor.py::BatchProcessor`): forced `strict=True` tool call to `extract_document`.
- Claude (`extraction/claude_engine.py`, `batch/claude_batch_processor.py`): Claude Opus 5.5 returns a 400 for a forced `tool_choice`, so it uses structured outputs (`output_config.format` with `CLAUDE_OUTPUT_SCHEMA`). That schema is `EXTRACTION_JSON_SCHEMA` without `minimum`/`maximum`, which structured outputs reject; the validation layers still enforce the ranges. Few-shot examples are stored in OpenAI format and converted by `to_claude_messages`. Single calls opt into server-side refusal fallbacks (beta header plus `fallbacks` in `extra_body`, since the installed SDK has no keyword for it). Batches must not send `fallbacks`. Refusals and `max_tokens` cut-offs become `ExtractionResponseError`.

The flow is: document text → `ValidationRetryOrchestrator.extract_with_retry` → `ExtractedDocument` → `ConfidenceRouter.route` → auto_approve (Postgres audit log) or qa_sample / human_review (Redis sorted sets, served by the FastAPI review API).

**The extraction contract is defined in several places, and they must stay in sync.** If you add or change a field, update all of these, plus the prompt and the hand-built extraction dicts in tests, `few_shot.py` and `main.py`:
- `extraction/tool_schema.py`: `EXTRACTION_JSON_SCHEMA`. It is the OpenAI `strict=True` tool's parameters, the source of Claude's output schema, and validation layer 1. Strict mode needs every property of every object (including `confidence_scores`) listed in `required`, so optional fields are `anyOf [T, null]`, and `additionalProperties: false`. `tests/test_openai_contract.py` enforces this.
- `schemas/extraction.py`: Pydantic `ExtractedDocument` / `ConfidenceScores` (layer 2).
- `validation/semantic_rules.py`: cross-field business rules (layer 3), such as ISO dates, currency being required when `invoice_total` is set, `document_type_other_detail` being non-null if and only if the type is `other`, and every non-null field having a confidence score.
- `validation/orchestrator.py::_MERGE_GROUPS` lists the fields the chunk merge handles.

**Retry loop (`validation/orchestrator.py`):** this runs up to `config.MAX_RETRIES` times. Each attempt extracts (one call, or one call per chunk followed by a merge) and then `_validate_all` runs the three layers in order. A failure is classified by `_classify_failure`: a failure tagged `missing_required_field` (a required key omitted, as reported by JSON Schema or Pydantic) raises `NonResolvableExtractionError` immediately, and everything else feeds its error messages back into the next attempt through `RETRY_PROMPT_TEMPLATE` (`extraction/prompts.py`). When the engine gets an unusable reply (no tool call, or arguments that aren't valid JSON), it raises `ExtractionResponseError`, which is retried as `malformed_json`. When the retries run out, it raises `MaxRetriesExceededError`. Validators return a `ValidationResult` (`schemas/validation.py`) and don't raise.

**Chunking:** text longer than `MAX_TOKENS_PER_CHUNK * 4` characters is split into chunks that overlap by 200 characters. The chunks are extracted concurrently, both on the first attempt and on retries, so a retry never sends more than one chunk of text. `_merge_extractions` keeps, for each field group in `_MERGE_GROUPS`, the value from the most confident chunk (`invoice_total` and `currency` move together, as do `document_type` and its detail), takes the union of citations, and sets `overall` to the minimum of the field scores. The merged result goes through all three validation layers.

**Few-shot:** `FewShotLibrary.get_examples` chooses examples by matching whole-word keywords against the first 500 characters of the document. If nothing matches, it uses the generic narrative and table examples. Each example is three messages: user, assistant `tool_call`, and a `tool` reply with the same id. The API rejects a `tool_call` that has no reply.

**Routing:** documents with `overall` ≥ `CONFIDENCE_AUTO_APPROVE` (0.90) are auto-approved, those ≥ `CONFIDENCE_QA_SAMPLE` (0.65) go to qa_sample, and the rest go to human_review. An auto-approved document is moved down to qa_sample if any field in `CRITICAL_FIELDS` scores below the QA threshold. Each critical field needs its own score in `ConfidenceScores`; that's why `document_type` has one.

**Batch path (`batch/`):** `BaseBatchProcessor` holds the shared submit → poll → `recover_failed` flow, and `BatchPoller` takes a provider's `retrieve` and `is_terminal`. Claude uses Message Batches: requests are sent inline, the batch is done when `processing_status == "ended"`, results arrive in any order by `custom_id` as succeeded/errored/canceled/expired, and latency is the batch's `created_at` → `ended_at`. OpenAI uses the Batch API. `submit_batch` uploads the requests as a JSONL file (`purpose="batch"`) and creates the batch with `input_file_id`, building each request with `ExtractionEngine.build_batch_request_body` and `OPENAI_BATCH_MODEL`. `poll_until_complete` reads both `output_file_id` and `error_file_id`. It treats non-200 responses and malformed tool arguments as failures, and marks any submitted `custom_id` with no result (for example, in an expired batch) as failed, so `recover_failed` resubmits it. Latency is measured from the batch's `created_at` to the response's `created` timestamp. `BatchPoller` raises `BatchPollTimeoutError` after `BATCH_POLL_TIMEOUT_SECS`. `SLAAnalyzer` uses pandas to compute P50/P95/P99 latency, throughput, and pass rate against `SLA_TARGET_P95_SECS`.

All tunable thresholds and limits live in `extraction_pipeline/config.py`. Only the API key, the model names, and the DB/Redis URLs come from the environment.
