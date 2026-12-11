# Structured Data Extraction Pipeline

Turns unstructured documents (invoices, contracts, research papers, résumés, medical records) into validated JSON. You can choose **OpenAI** or **Claude** as the model provider. Every extraction is checked against a JSON schema and business rules, retried with error feedback when it fails, routed by confidence, and saved for review and audit.

## How it works

```
document text
   │
   ▼
ExtractionPipeline.process(document_id, text)
   │
   ├─ ValidationRetryOrchestrator         up to 3 attempts; errors are fed back to the model
   │    ├─ split long documents into chunks and merge the results
   │    ├─ pick 2 few-shot examples by keyword
   │    ├─ call the model: OpenAI (forced strict tool call) or Claude (structured JSON output)
   │    └─ validate: JSON Schema → Pydantic → business rules
   │
   ├─ ConfidenceRouter                    overall ≥ 0.90 auto_approve · ≥ 0.65 qa_sample · else human_review
   │                                      (a critical field below 0.65 also moves a document to QA)
   │
   ├─ Postgres audit log                  every run, field scores, failures, review decisions
   └─ Redis review queues                 qa_sample and human_review, served by the review API
```

- **Failed extractions:** a document that never produces a valid extraction, or whose API call fails (rate limit, timeout, server error), goes to `human_review` with its error messages instead of raising an error. The audit log keeps those messages. A configuration problem such as a bad API key stops the run instead, because it would fail every document.
- **Document ids:** results are always stored under the id you submitted, even if the model echoes back a different one.
- **Storage is best-effort:** if Postgres or Redis is unavailable, the result is still returned, with a warning that says what wasn't saved.
- **Batches:** batches are submitted through `BatchProcessor` (OpenAI Batch API) or `ClaudeBatchProcessor` (Claude Message Batches API). Failed requests are resubmitted once. `ExtractionPipeline.process_batch_results` then runs the same validation and routing on every result and saves the batch's SLA report (P50/P95/P99 latency, throughput, pass rate).

## Quick start

```bash
pip install -r requirements.txt        # Python 3.11+
cp .env.example .env                   # choose a provider and add credentials

python main.py                         # offline demos: no API key, Postgres or Redis needed
python main.py --init-db               # create or update the Postgres tables (safe to re-run)
python main.py --demo                  # extract 3 sample documents (live API call)
python main.py --demo --provider anthropic
python main.py --batch                 # 5 documents through the batch API (live API call)

uvicorn extraction_pipeline.review.api:app --reload   # review API
pytest                                 # test suite; no API key, Postgres or Redis needed
```

**Claude credentials:** run `ant auth login` or set `ANTHROPIC_API_KEY`.

## Using it from code

```python
from extraction_pipeline.pipeline import ExtractionPipeline

pipeline = ExtractionPipeline()                 # provider from LLM_PROVIDER
result = await pipeline.process("inv-42", text)

result.route          # ReviewRoute.auto_approve | qa_sample | human_review
result.document       # ExtractedDocument, or None if extraction failed
result.error_messages # why it failed, if it did
result.warnings       # anything not written to Postgres/Redis
```

## Extracted fields

`document_type` (`invoice`, `contract`, `research_paper`, `resume`, `medical_record` or `other`, plus `document_type_other_detail`), `title`, `author`, `publication_date` (ISO `YYYY-MM-DD`), `invoice_total` and `currency`, and `citations`. Each field has a 0–1 confidence score, and `overall` is the lowest of them. A field that isn't in the document is `null`, never guessed.

## Review API

| Endpoint | Purpose |
|---|---|
| `GET /queue/human-review`, `GET /queue/qa-sample` | Lowest-confidence items first (`?limit=20`) |
| `POST /review/{document_id}` | Record `approve` / `reject` / `correct` (with `corrections`) and take the document off the queues. Returns 503 and keeps it queued if the decision can't be saved |
| `GET /health` | Liveness check |
| `GET /analytics/dashboard` | Not implemented yet: returns zeros |

## Configuration

These environment variables are read from `.env`. Thresholds and limits are constants in `extraction_pipeline/config.py`.

| Variable | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` | `openai` | `openai` or `anthropic` |
| `OPENAI_API_KEY` | | OpenAI credentials |
| `OPENAI_MODEL` / `OPENAI_BATCH_MODEL` | `gpt-4o` / `gpt-4o-mini` | OpenAI models |
| `ANTHROPIC_API_KEY` | | Claude credentials (or `ant auth login`) |
| `ANTHROPIC_MODEL` / `ANTHROPIC_BATCH_MODEL` | `claude-opus-5-5` | Claude models |
| `ANTHROPIC_EFFORT` | `medium` | `low` · `medium` · `high` · `xhigh` · `max` |
| `DATABASE_URL` | `postgresql://localhost/extraction_pipeline` | Audit log and SLA metrics |
| `REDIS_URL` | `redis://localhost:6379/0` | Review queues |

| Constant (`config.py`) | Default | Purpose |
|---|---|---|
| `MAX_RETRIES` | 3 | Extraction attempts per document |
| `MAX_TOKENS_PER_CHUNK` | 6000 | Above this (≈ 4 chars/token), documents are chunked |
| `CONFIDENCE_AUTO_APPROVE` / `CONFIDENCE_QA_SAMPLE` | 0.90 / 0.65 | Routing thresholds |
| `CRITICAL_FIELDS` | `invoice_total`, `document_type`, `author` | Low confidence on any of these moves a document to QA |
| `SLA_TARGET_P95_SECS` | 30 | Batch latency target |
| `BATCH_POLL_TIMEOUT_SECS` | 25 h | Stop waiting for a batch after this long |

## Project layout

```
main.py                      CLI: offline demos, live demo/batch, --init-db
extraction_pipeline/
├── pipeline.py              ExtractionPipeline: extract → route → persist
├── config.py                environment settings and tunable constants
├── testing.py               scripted engine and fixtures (tests and offline demos)
├── extraction/              engines (base, openai_engine, claude_engine), factory, prompts,
│                            few-shot examples, the shared JSON schema (tool_schema.py)
├── validation/              orchestrator (retry loop, chunking) and the three validators
├── routing/                 ConfidenceRouter
├── batch/                   OpenAI and Claude batch processors, poller, SLA analyzer
├── review/                  Redis queue manager and FastAPI review API
├── storage/                 Postgres pool and tables, audit logger, SLA analytics writer
├── schemas/                 Pydantic models
└── tests/                   pytest suite
```
