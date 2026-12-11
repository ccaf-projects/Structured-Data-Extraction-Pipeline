"""Few-shot example selection and message structure."""
from __future__ import annotations

from extraction_pipeline.extraction.few_shot import FewShotLibrary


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
