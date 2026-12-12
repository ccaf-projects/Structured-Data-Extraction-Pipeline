"""
Command-line entry point for the Structured Data Extraction Pipeline.

  python main.py                     Offline demos (no API key, database or Redis needed)
  python main.py --retry-demo        Retry loop fixing a bad date, with a scripted model
  python main.py --benchmark         SLA report for 100 simulated batch results
  python main.py --architecture      Print the pipeline flow
  python main.py --init-db           Create the Postgres tables (DATABASE_URL)
  python main.py --demo              Extract 3 sample documents (live API call)
  python main.py --file PATH ...     Extract each text file, e.g. samples/*.txt (live API call)
  python main.py --batch             Extract 5 documents as a batch (live API call)
  --provider openai|anthropic        LLM for --demo/--batch (default: LLM_PROVIDER, else openai)
"""
from __future__ import annotations

import argparse
import asyncio
import random

from extraction_pipeline import config
from extraction_pipeline.batch.sla_analyzer import SLAAnalyzer
from extraction_pipeline.extraction.factory import resolve_provider
from extraction_pipeline.pipeline import ExtractionPipeline, PipelineResult
from extraction_pipeline.routing.confidence_router import ConfidenceRouter
from extraction_pipeline.schemas.batch import BatchJob, BatchRequest, BatchResult
from extraction_pipeline.testing import make_mock_engine, make_raw_extraction
from extraction_pipeline.validation.orchestrator import ValidationRetryOrchestrator

ARCHITECTURE = """
  document text
       │
       ▼
  ExtractionPipeline.process ─────────────────────────────────────────────┐
       │                                                                  │
       ▼                                                                  │
  ValidationRetryOrchestrator   (≤ 3 attempts, errors fed back)           │
   ├─ split into chunks if > MAX_TOKENS_PER_CHUNK, merge results          │
   ├─ few-shot examples chosen by keyword                                 │
   ├─ engine: OpenAI (forced strict tool call) | Claude (structured JSON) │
   └─ validate: JSON Schema → Pydantic → business rules                   │
       │ valid                                    │ failed                │
       ▼                                          ▼                       │
  ConfidenceRouter                           human_review                 │
   ├─ ≥ 0.90 auto_approve ──► Postgres audit log                          │
   ├─ ≥ 0.65 qa_sample    ──► audit log + Redis queue ──► review API      │
   └─ < 0.65 human_review ──► audit log + Redis queue ──► review API      │
                                                                          │
  Batch: BatchProcessor (OpenAI) | ClaudeBatchProcessor (Claude)          │
   submit → poll → resubmit failures → process_batch_results ─────────────┘
                                       (same validation and routing)
                                       + SLA report → Postgres
"""


def _credentials_ok(provider: str) -> bool:
    if provider == "openai" and not config.OPENAI_API_KEY:
        print("[ERROR] OPENAI_API_KEY not set. Set it in .env or the environment.")
        return False
    # The Anthropic SDK finds ANTHROPIC_API_KEY or an `ant auth login` profile itself.
    return True


def _print_result(result: PipelineResult) -> None:
    print(f"\n[{result.document_id}] → {result.route.value}")
    if result.document:
        doc = result.document
        print(f"  Type      : {doc.document_type.value}")
        print(f"  Title     : {doc.title}")
        print(f"  Author    : {doc.author}")
        print(f"  Date      : {doc.publication_date}")
        print(f"  Total     : {doc.invoice_total} {doc.currency or ''}")
        print(f"  Confidence: {doc.confidence_scores.overall:.2f}")
    for message in result.error_messages:
        print(f"  Error     : {message}")
    for warning in result.warnings:
        print(f"  Not saved : {warning}")


# ── Live modes ───────────────────────────────────────────────────────────────

async def demo_mode(provider: str) -> None:
    print(f"\n── Live extraction ({provider}) ─────────────────────────────────")
    if not _credentials_ok(provider):
        return
    from extraction_pipeline.extraction.factory import create_engine

    pipeline = ExtractionPipeline(
        orchestrator=ValidationRetryOrchestrator(engine=create_engine(provider))
    )
    documents = [
        ("doc-demo-invoice", "Invoice #INV-001\nDate: 2024-07-15\nInvoice Total: USD 4,592.50"),
        ("doc-demo-paper", "Quantum Computing Review\nBy: Dr. Jane Smith\nPublished: 2023-03-01\n"
                           "Abstract: This paper reviews...\nReferences:\n"
                           "[1] Feynman RP. Simulating physics. 1982."),
        ("doc-demo-ambiguous", "GOVERNMENT FILING — Annual Report 2023\n"
                               "Filed by: Acme Corp. No invoice, no citations."),
    ]
    for doc_id, text in documents:
        _print_result(await pipeline.process(doc_id, text))


async def file_mode(provider: str, paths: list[str]) -> None:
    print(f"\n── Live extraction from files ({provider}) ──────────────────────")
    if not _credentials_ok(provider):
        return
    from pathlib import Path

    from extraction_pipeline.extraction.factory import create_engine

    pipeline = ExtractionPipeline(
        orchestrator=ValidationRetryOrchestrator(engine=create_engine(provider))
    )
    for raw_path in paths:
        path = Path(raw_path)
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as exc:
            print(f"\n[{path}] skipped: {exc}")
            continue
        _print_result(await pipeline.process(path.stem, text))


async def batch_mode(provider: str) -> None:
    print(f"\n── Batch extraction ({provider}, 5 documents) ──────────────────")
    if not _credentials_ok(provider):
        return
    from extraction_pipeline.batch.factory import create_batch_processor

    texts = [
        "Invoice #INV-101\nDate: 2024-07-15\nInvoice Total: USD 1,250.00",
        "Invoice #INV-102\nBill To: Acme Corp\nAmount Due: EUR 980.40",
        "SERVICE AGREEMENT\nThis Agreement is entered into as of 14 February 2025 by TechCorp Inc.",
        "Deep Learning Survey\nAuthors: A. Rivera\nPublished: 2023-05-01\nAbstract: We survey...",
        "Meeting notes: discussed the roadmap. No dates or totals recorded.",
    ]
    documents = [
        BatchRequest(custom_id=f"batch-doc-{i}", document_id=f"batch-doc-{i}", document_text=t)
        for i, t in enumerate(texts, start=1)
    ]
    job, recovery = await create_batch_processor(provider).process_batch(documents)
    for result in await ExtractionPipeline().process_batch_results(job, recovery):
        _print_result(result)
    print(SLAAnalyzer().analyze(job, recovery).print_table())


async def init_db_mode() -> None:
    from extraction_pipeline.storage.db import close_pool, init_schema

    await init_schema()
    await close_pool()
    print(f"Tables created (or already present) in {config.DATABASE_URL}")


# ── Offline demos ────────────────────────────────────────────────────────────

async def retry_demo_mode() -> None:
    print("\n── Retry loop (scripted model, no API call) ─────────────────────")
    bad = make_raw_extraction(
        document_id="doc-retry-demo", document_type="research_paper",
        title="Climate Dynamics Study", author="Prof. Lee", publication_date="March 2024",
        invoice_total=None, currency=None, title_conf=0.99, author_conf=0.99,
        date_conf=0.85, total_conf=None, overall_confidence=0.85,
    )
    good = {**bad, "publication_date": "2024-03-01"}

    orchestrator = ValidationRetryOrchestrator(engine=make_mock_engine([bad, good]))
    doc, metrics = await orchestrator.extract_with_retry("doc-retry-demo", "Research paper text.")
    route = ConfidenceRouter().route(doc).route

    print("  Attempt 1 date : 'March 2024'  → rejected (not ISO 8601), error sent back")
    print(f"  Attempt 2 date : '{doc.publication_date}'  → passes all three layers")
    print(f"  Attempts       : {metrics.attempt_count}  ({metrics.final_status})")
    print(f"  Route          : {route.value} (overall confidence {doc.confidence_scores.overall:.2f})")


async def benchmark_mode() -> None:
    print("\n── SLA report for 100 simulated batch results ───────────────────")
    rng = random.Random(42)
    results = [
        BatchResult(custom_id=f"doc-{i:03d}", document_id=f"doc-{i:03d}", success=True,
                    latency_ms=max(500, int(rng.gauss(8000, 3000))))
        for i in range(100)
    ]
    job = BatchJob(batch_id="benchmark-001", status="completed", submitted_count=100,
                   completed_count=100, results=results)
    print(SLAAnalyzer().analyze(job).print_table())


def main() -> None:
    parser = argparse.ArgumentParser(description="Structured Data Extraction Pipeline")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--demo", action="store_true", help="extract 3 sample documents (live API call)")
    mode.add_argument("--file", nargs="+", metavar="PATH",
                      help="extract each text file, e.g. samples/*.txt (live API call)")
    mode.add_argument("--batch", action="store_true", help="extract 5 documents as a batch (live API call)")
    mode.add_argument("--retry-demo", action="store_true", help="retry loop with a scripted model (offline)")
    mode.add_argument("--benchmark", action="store_true", help="SLA report for simulated results (offline)")
    mode.add_argument("--architecture", action="store_true", help="print the pipeline flow")
    mode.add_argument("--init-db", action="store_true", help="create the Postgres tables")
    parser.add_argument("--provider", choices=["openai", "anthropic"], default=None,
                        help="LLM for --demo/--batch (default: LLM_PROVIDER, else openai)")
    args = parser.parse_args()

    try:
        _run(args)
    except Exception as exc:
        from extraction_pipeline.pipeline import _is_configuration_error
        if not _is_configuration_error(exc):
            raise
        # Bad key, no access, unknown model or no credit left: every document would fail.
        raise SystemExit(f"\n[STOPPED] {type(exc).__name__}: {exc}")


def _run(args: argparse.Namespace) -> None:
    if args.architecture:
        print(ARCHITECTURE)
    elif args.init_db:
        asyncio.run(init_db_mode())
    elif args.demo:
        asyncio.run(demo_mode(resolve_provider(args.provider)))
    elif args.file:
        asyncio.run(file_mode(resolve_provider(args.provider), args.file))
    elif args.batch:
        asyncio.run(batch_mode(resolve_provider(args.provider)))
    elif args.retry_demo:
        asyncio.run(retry_demo_mode())
    elif args.benchmark:
        asyncio.run(benchmark_mode())
    else:
        print("Offline demos (no API key, database or Redis needed). Use --help for all modes.")
        asyncio.run(retry_demo_mode())
        asyncio.run(benchmark_mode())


if __name__ == "__main__":
    main()
