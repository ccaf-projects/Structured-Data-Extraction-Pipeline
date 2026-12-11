"""
Overall confidence covers only critical fields (#2), and the calibration report compares
field scores with reviewer decisions (#1).
"""
from __future__ import annotations

from fastapi.testclient import TestClient

from extraction_pipeline import config
from extraction_pipeline.review import api
from extraction_pipeline.routing.calibration import build_report, label_rows, suggest_threshold
from extraction_pipeline.routing.confidence_router import ConfidenceRouter
from extraction_pipeline.schemas.review import ReviewRoute
from extraction_pipeline.validation.orchestrator import compute_overall, validate_extraction


def _raw(citations_conf: float | None = 0.70, author_conf: float = 0.97) -> dict:
    return {
        "document_id": "doc-cal",
        "document_type": "research_paper",
        "document_type_other_detail": None,
        "title": "Paper",
        "author": "Jane Smith",
        "publication_date": "2024-01-01",
        "invoice_total": None,
        "currency": None,
        "citations": ["Ref A"] if citations_conf is not None else None,
        "confidence_scores": {
            "overall": 0.10,  # the model's own figure; validation replaces it
            "document_type": 0.99,
            "title": 0.95,
            "author": author_conf,
            "publication_date": 0.93,
            "invoice_total": None,
            "citations": citations_conf,
        },
    }


# ── #2: overall over critical fields ─────────────────────────────────────────

def test_compute_overall_uses_critical_fields_only():
    scores = {"overall": 0.1, "document_type": 0.99, "author": 0.92, "citations": 0.40, "title": 0.5}
    assert compute_overall(scores) == 0.92


def test_compute_overall_falls_back_to_all_fields():
    assert compute_overall({"overall": 0.1, "title": 0.8, "citations": 0.6}) == 0.6
    assert compute_overall({"overall": 0.1}) is None


def test_validation_replaces_self_reported_overall():
    result, doc = validate_extraction(_raw())
    assert result.passed
    assert doc.confidence_scores.overall == 0.97  # min(document_type 0.99, author 0.97)


def test_middling_non_critical_field_no_longer_blocks_auto_approve():
    _, doc = validate_extraction(_raw(citations_conf=0.70))
    item = ConfidenceRouter().route(doc)
    assert item.route == ReviewRoute.auto_approve


def test_low_non_critical_field_still_escalates_to_qa_sample():
    _, doc = validate_extraction(_raw(citations_conf=0.40))
    item = ConfidenceRouter().route(doc)
    assert item.route == ReviewRoute.qa_sample
    assert item.flagged_fields == ["citations"]


def test_low_critical_field_goes_to_human_review():
    _, doc = validate_extraction(_raw(author_conf=0.50))
    assert ConfidenceRouter().route(doc).route == ReviewRoute.human_review


# ── #1: calibration ─────────────────────────────────────────────────────────

def _row(doc, decision, field, conf, corrections=None):
    return {"document_id": doc, "decision": decision, "corrections": corrections,
            "field_name": field, "confidence": conf}


def test_labels_follow_review_decision():
    df, _ = label_rows([
        _row("a", "approve", "author", 0.9),
        _row("b", "reject", "author", 0.9),
        _row("c", "correct", "author", 0.9, '{"author": "X"}'),     # JSONB as text
        _row("c", "correct", "title", 0.9, '{"author": "X"}'),
        _row("d", "correct", "invoice_total", 0.9, {"currency": "EUR"}),  # grouped score
        _row("e", "correct", "author", 0.9, ["title"]),               # list of field names
    ])
    assert df["correct"].tolist() == [True, False, False, True, False, True]


def test_suggests_lowest_threshold_meeting_target():
    # author scores 0.70–0.79 are wrong half the time; 0.80+ always right.
    rows = []
    for i in range(40):
        rows.append(_row(f"hi{i}", "approve", "author", 0.85))
    for i in range(20):
        decision = "approve" if i % 2 else "correct"
        rows.append(_row(f"lo{i}", decision, "author", 0.75, {"author": "fixed"}))
    df, _ = label_rows(rows)
    assert suggest_threshold(df, target_accuracy=0.98, min_samples=30) == 0.76


def test_non_critical_fields_do_not_drive_suggestion():
    rows = [_row(f"d{i}", "approve", "citations", 0.6) for i in range(50)]
    assert suggest_threshold(label_rows(rows)[0], min_samples=30) is None


def test_report_buckets_and_notes():
    rows = [_row(f"d{i}", "approve", "author", 0.7) for i in range(10)]
    rows += [_row(f"e{i}", "reject", "document_type", 1.0) for i in range(5)]
    report = build_report(rows, min_samples=30)

    assert report.reviewed_documents == 15
    by_bucket = {b.bucket: b for b in report.buckets}
    assert by_bucket["0.65–0.80"].accuracy == 1.0
    assert by_bucket["0.95–1.00"].samples == 5  # 1.0 lands in the top bucket
    assert by_bucket["0.95–1.00"].accuracy == 0.0
    assert report.suggested_auto_approve is None
    assert len(report.notes) == 2
    assert report.current_auto_approve == config.CONFIDENCE_AUTO_APPROVE


def test_empty_report():
    report = build_report([])
    assert report.scored_fields == 0 and report.suggested_auto_approve is None


def test_calibration_endpoint(monkeypatch):
    seen = {}

    async def rows(since_days=None):
        seen["since_days"] = since_days
        return [_row("a", "approve", "author", 0.92)]
    monkeypatch.setattr(api, "_load_calibration_rows", rows)
    client = TestClient(api.app)
    assert client.get("/analytics/calibration").json()["reviewed_documents"] == 1
    assert client.get("/analytics/calibration?since_days=30").status_code == 200
    assert seen["since_days"] == 30
    assert client.get("/analytics/calibration?since_days=0").status_code == 422


def test_calibration_endpoint_db_down(monkeypatch):
    async def rows(since_days=None):
        raise ConnectionError("postgres down")
    monkeypatch.setattr(api, "_load_calibration_rows", rows)
    assert TestClient(api.app).get("/analytics/calibration").status_code == 503


# ── Edge cases ───────────────────────────────────────────────────────────────

def test_bad_rows_are_skipped_and_counted():
    rows = [
        _row("ok", "approve", "author", 0.9),
        _row("a", "approve", "author", None),
        _row("b", "approve", "author", float("nan")),
        _row("c", "approve", "author", 1.5),
        _row("d", "approve", "author", "0.9"),
        _row("e", "escalate", "author", 0.9),
        _row("f", "correct", "author", 0.9, "{not json"),
        _row("g", "correct", "author", 0.9, None),
        _row("h", "correct", "author", 0.9, {}),
        _row("i", "correct", "author", 0.9, 42),
        _row("j", "approve", None, 0.9),
    ]
    df, skipped = label_rows(rows)
    assert df["document_id"].tolist() == ["ok"]
    assert skipped == {
        "invalid_confidence": 4, "unknown_decision": 1,
        "unreadable_corrections": 4, "missing_field_name": 1,
    }
    report = build_report(rows)
    assert report.scored_fields == 1
    assert report.skipped_rows == skipped
    assert any("Left out 10" in n for n in report.notes)


def test_all_rows_unusable_gives_empty_report():
    report = build_report([_row("a", "approve", "author", None)])
    assert report.scored_fields == 0 and report.buckets == []
    assert report.skipped_rows == {"invalid_confidence": 1}


def test_messy_bucket_config_is_normalised(monkeypatch):
    monkeypatch.setattr(config, "CALIBRATION_BUCKETS", [0.9, 0.5, 0.5, 2.0, float("nan")])
    report = build_report([_row("a", "approve", "author", 0.0), _row("b", "approve", "author", 1.0)])
    assert [b.bucket for b in report.buckets] == ["0.00–0.50", "0.90–1.00"]


def test_compute_overall_ignores_junk_values():
    scores = {"overall": 0.5, "author": "high", "document_type": True,
              "invoice_total": float("nan"), "title": 0.8}
    assert compute_overall(scores) == 0.8
    assert compute_overall(None) is None


def test_merge_survives_malformed_chunk_scores():
    from extraction_pipeline.validation.orchestrator import _merge_extractions

    first = _raw()
    first["confidence_scores"] = None
    second = _raw()
    second["confidence_scores"]["author"] = "very sure"
    second["citations"] = "Ref B"  # not a list: must not be split into characters
    merged = _merge_extractions([first, second])
    assert merged["citations"] == ["Ref A"]
    assert isinstance(merged["confidence_scores"], dict)


# ── Review submissions ───────────────────────────────────────────────────────

class _Queue:
    async def remove(self, route, document_id):
        pass


class _Audit:
    def __init__(self):
        self.reviews = []

    async def log_review(self, document_id, decision, corrections=None, reviewer_id=None):
        self.reviews.append(decision.value)


def test_review_submissions_must_be_consistent(monkeypatch):
    audit = _Audit()
    monkeypatch.setattr(api, "_queue", _Queue())
    monkeypatch.setattr(api, "_audit", audit)
    client = TestClient(api.app)

    bad = [
        {"decision": "correct"},
        {"decision": "correct", "corrections": {}},
        {"decision": "approve", "corrections": {"author": "X"}},
        {"decision": "correct", "corrections": {"autor": "X"}},
        {"decision": "correct", "corrections": {"confidence_scores": {}}},
    ]
    for body in bad:
        assert client.post("/review/doc-1", json=body).status_code == 422, body
    assert audit.reviews == []

    assert client.post("/review/doc-1", json={"decision": "reject"}).status_code == 200
    assert client.post("/review/doc-1", json={
        "decision": "correct", "corrections": {"document_type_other_detail": "memo"},
    }).status_code == 200
    assert audit.reviews == ["reject", "correct"]


async def test_log_review_links_latest_successful_run():
    from extraction_pipeline.schemas.review import ReviewDecision
    from extraction_pipeline.storage.audit_log import AuditLogger

    class Pool:
        async def execute(self, sql, *args):
            self.sql, self.args = sql, args

    pool = Pool()
    await AuditLogger(pool).log_review("doc-1", ReviewDecision.correct, {"author": "X"}, "r-1")
    assert "extraction_run_id" in pool.sql and "success" in pool.sql
    assert pool.args == ("doc-1", "r-1", "correct", '{"author": "X"}')
