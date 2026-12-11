"""
Offline helpers: canned extraction dicts and a scripted engine. Used by the test
suite and by the offline demos in main.py, so neither needs an API key.
"""
from __future__ import annotations

from unittest.mock import MagicMock

from extraction_pipeline.schemas.extraction import ExtractedDocument


# ── Raw extraction dict factories ────────────────────────────────────────────

def make_raw_extraction(
    document_id: str = "doc-001",
    document_type: str = "invoice",
    document_type_other_detail=None,
    title=None,
    author=None,
    publication_date="2024-07-15",
    invoice_total=4592.50,
    currency="USD",
    citations=None,
    overall_confidence=0.95,
    doc_type_conf=0.95,
    title_conf=None,
    author_conf=None,
    date_conf=0.99,
    total_conf=0.97,
    citations_conf=None,
) -> dict:
    return {
        "document_id": document_id,
        "document_type": document_type,
        "document_type_other_detail": document_type_other_detail,
        "title": title,
        "author": author,
        "publication_date": publication_date,
        "invoice_total": invoice_total,
        "currency": currency,
        "citations": citations,
        "confidence_scores": {
            "overall": overall_confidence,
            "document_type": doc_type_conf,
            "title": title_conf,
            "author": author_conf,
            "publication_date": date_conf,
            "invoice_total": total_conf,
            "citations": citations_conf,
        },
    }


def make_extracted_document(**kwargs) -> ExtractedDocument:
    raw = make_raw_extraction(**kwargs)
    return ExtractedDocument.model_validate(raw)


# ── Mock OpenAIExtractionEngine factories ──────────────────────────────────────────

def make_mock_engine(return_values: list[dict]) -> MagicMock:
    """
    An engine whose extract() returns each item in turn (raising it if it is an
    exception). Raises RuntimeError once the items run out.
    """
    engine = MagicMock()
    call_count = {"n": 0}

    async def mock_extract(*args, **kwargs):
        idx = call_count["n"]
        call_count["n"] += 1
        if idx >= len(return_values):
            raise RuntimeError("mock engine exhausted")
        result = return_values[idx]
        if isinstance(result, Exception):
            raise result
        return result

    engine.extract = mock_extract
    return engine
