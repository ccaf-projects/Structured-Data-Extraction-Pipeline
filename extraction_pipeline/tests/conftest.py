"""Shared fixtures and mock factories for all tests. No API key required."""
from __future__ import annotations

import pytest


# ── Sample document texts ────────────────────────────────────────────────────

INVOICE_TEXT = """\
INVOICE
Invoice #: INV-2024-0892
Date: 2024-07-15
Bill To: Acme Corporation
Services rendered: Cloud infrastructure consulting
Invoice Total: USD 4,592.50
Payment due within 30 days.
"""

RESEARCH_PAPER_TEXT = """\
Quantum Entanglement in Distributed Systems
Authors: Dr. Sarah Chen, Prof. Michael Torres
Published: March 15, 2024 in Journal of Quantum Computing
Abstract: This paper examines the role of quantum entanglement.
References:
[1] Einstein A et al. Phys Rev. 1935;47:777.
"""

SPARSE_TEXT = """\
This document contains minimal metadata.
The content discusses various topics without identifying the author or date.
"""

CONTRACT_TEXT = """\
SERVICE AGREEMENT
This Service Agreement is entered into as of 14 February 2025
by and between TechCorp Inc. and ClientCo Ltd.
WHEREAS, Provider desires to provide software development services.
"""

AMBIGUOUS_TEXT = """\
GOVERNMENT FILING — FORM 10-K
Filing Entity: Acme Corp
Fiscal Year End: December 31, 2023
This filing does not include invoice information.
"""

LONG_TEXT = ("A" * 100 + "\n") * 300  # ~30k chars, will trigger chunking


# Factories live in extraction_pipeline/testing.py so main.py's offline demos can use them too.
from extraction_pipeline.testing import (  # noqa: E402,F401  (re-exported for tests)
    make_extracted_document,
    make_mock_engine,
    make_raw_extraction,
)


# ── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def invoice_raw() -> dict:
    return make_raw_extraction()


@pytest.fixture
def research_paper_raw() -> dict:
    return make_raw_extraction(
        document_id="doc-002",
        document_type="research_paper",
        title="Quantum Entanglement in Distributed Systems",
        author="Dr. Sarah Chen",
        publication_date="2024-03-15",
        invoice_total=None,
        currency=None,
        citations=["Einstein A et al. Phys Rev. 1935;47:777."],
        overall_confidence=0.95,
        title_conf=0.99,
        author_conf=0.99,
        date_conf=0.97,
        total_conf=None,
        citations_conf=0.95,
    )
