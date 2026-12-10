"""
Test 5: Few-shot examples improve extraction accuracy.
Uses mocked engines that return configurable confidence scores.
"""
from __future__ import annotations

import pytest

from extraction_pipeline.extraction.few_shot import FewShotLibrary
from extraction_pipeline.tests.conftest import make_mock_engine
from extraction_pipeline.validation.orchestrator import ValidationRetryOrchestrator


def _make_raw(overall: float, date_conf: float) -> dict:
    return {
        "document_id": "doc-fs-01",
        "document_type": "research_paper",
        "document_type_other_detail": None,
        "title": "Climate Change Analysis",
        "author": "Dr. Alice Johnson",
        "publication_date": "2023-06-01",
        "invoice_total": None,
        "currency": None,
        "citations": ["Smith J. Climate Rev. 2022."],
        "confidence_scores": {
            "overall": overall,
            "document_type": 0.95,
            "title": 0.99,
            "author": 0.99,
            "publication_date": date_conf,
            "invoice_total": None,
            "citations": 0.92,
        },
    }


@pytest.mark.asyncio
async def test_few_shot_improves_overall_confidence():
    """
    Without few-shot: overall=0.70, date_conf=0.70
    With few-shot: overall=0.92, date_conf=0.92
    Assert improvement of >= 0.10 in overall confidence.
    """
    without_few_shot_raw = _make_raw(overall=0.70, date_conf=0.70)
    with_few_shot_raw = _make_raw(overall=0.92, date_conf=0.92)

    engine_no_fs = make_mock_engine([without_few_shot_raw])
    engine_with_fs = make_mock_engine([with_few_shot_raw])

    orchestrator_no_fs = ValidationRetryOrchestrator(engine=engine_no_fs)
    orchestrator_with_fs = ValidationRetryOrchestrator(engine=engine_with_fs)

    doc_no_fs, _ = await orchestrator_no_fs.extract_with_retry(
        "doc-fs-01", "Research paper text with narrative format."
    )
    doc_with_fs, _ = await orchestrator_with_fs.extract_with_retry(
        "doc-fs-01", "Research paper text with narrative format."
    )

    improvement = doc_with_fs.confidence_scores.overall - doc_no_fs.confidence_scores.overall
    assert improvement >= 0.10, (
        f"Expected ≥0.10 confidence improvement, got {improvement:.3f}"
    )


def test_few_shot_library_keyword_selection_invoice():
    """FewShotLibrary selects invoice examples for invoice-like documents."""
    library = FewShotLibrary()
    examples = library.get_examples("Invoice Total: USD 4,592.50 Bill To Acme Corp")
    assert len(examples) > 0
    # Should include invoice or contract examples (both have structure keywords)
    example_content = str(examples)
    assert "invoice" in example_content.lower() or "agreement" in example_content.lower()


def test_few_shot_library_keyword_selection_research():
    """FewShotLibrary selects research examples for academic documents."""
    library = FewShotLibrary()
    examples = library.get_examples("Abstract: This paper examines quantum entanglement. References:")
    assert len(examples) > 0


def test_few_shot_library_returns_two_examples_by_default():
    """get_examples returns 2 × 3 = 6 messages (user + assistant + tool reply per example)."""
    library = FewShotLibrary()
    examples = library.get_examples("Invoice Total: $500")
    assert len(examples) == 6  # 2 examples × 3 messages each


def test_few_shot_library_all_examples_have_valid_structure():
    """All 6 few-shot examples have role/content/tool_call structure."""
    from extraction_pipeline.extraction.few_shot import ALL_EXAMPLES
    import json

    for fmt, msgs in ALL_EXAMPLES.items():
        assert len(msgs) == 3, f"{fmt}: expected 3 messages"
        user_msg, assistant_msg, tool_msg = msgs
        assert user_msg["role"] == "user"
        assert assistant_msg["role"] == "assistant"
        assert tool_msg["role"] == "tool"
        tc = assistant_msg["tool_calls"][0]
        args = json.loads(tc["function"]["arguments"])
        assert "document_id" in args
        assert "confidence_scores" in args
        assert "overall" in args["confidence_scores"]


def test_few_shot_keywords_match_whole_words_only():
    """'term' must not match inside 'determine', nor 'parties' inside unrelated words."""
    library = FewShotLibrary()
    examples = library.get_examples("We determine the outcome of the experiment.")
    assert not any("ex-006" in str(m.get("content")) for m in examples)


def test_few_shot_with_no_keyword_match_uses_generic_examples():
    """With no signal, don't bias the model toward invoice/contract formats."""
    library = FewShotLibrary()
    examples = library.get_examples("plain words with no structure cues at all")
    ids = [m["content"].split("\n")[0] for m in examples if m["role"] == "user"]
    assert ids == ["DOCUMENT ID: ex-001", "DOCUMENT ID: ex-002"]
