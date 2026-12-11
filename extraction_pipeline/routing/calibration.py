"""
Confidence calibration: do the model's field scores match how often reviewers find the
field right? Built from review_decisions joined to the field_confidence_scores of the
extraction each review judged.

A field counts as correct when the reviewer approved the document, or chose "correct"
without touching that field. "reject" counts every field as wrong. Corrections are keyed
by field name; currency and document_type_other_detail share their group's score.

Bad rows don't break the report: a score that isn't a number in [0, 1], an unknown
decision, or a "correct" whose corrections can't be read is left out and counted in
`skipped_rows`.

Only reviewed documents are seen, i.e. qa_sample and human_review: auto-approved ones
never reach a reviewer, so the top score band is thin unless some are QA-sampled.
"""
from __future__ import annotations

import json
import math
from collections import Counter
from typing import Optional

import pandas as pd
from pydantic import BaseModel

from extraction_pipeline import config

# Corrected field → the confidence score that covers it
_SCORE_KEY = {"currency": "invoice_total", "document_type_other_detail": "document_type"}
_COLUMNS = ["document_id", "decision", "corrections", "field_name", "confidence"]


class BucketStats(BaseModel):
    bucket: str
    samples: int
    mean_confidence: float
    accuracy: float


class FieldStats(BaseModel):
    field: str
    samples: int
    mean_confidence: float
    accuracy: float


class CalibrationReport(BaseModel):
    reviewed_documents: int
    scored_fields: int
    skipped_rows: dict[str, int]
    buckets: list[BucketStats]
    fields: list[FieldStats]
    expected_calibration_error: Optional[float]
    current_auto_approve: float
    suggested_auto_approve: Optional[float]
    target_accuracy: float
    min_samples: int
    notes: list[str]


class _Unreadable(Exception):
    pass


def _corrected_score_keys(corrections) -> set[str]:
    """
    Score keys a "correct" decision touched. Accepts a dict (field → value), a list of
    field names, or either as JSON text (asyncpg returns JSONB as text). Raises
    _Unreadable for anything else, including an empty correction.
    """
    if isinstance(corrections, (bytes, bytearray)):
        corrections = corrections.decode("utf-8", errors="replace")
    if isinstance(corrections, str):
        try:
            corrections = json.loads(corrections)
        except ValueError as exc:
            raise _Unreadable from exc
    if isinstance(corrections, dict):
        names = corrections.keys()
    elif isinstance(corrections, list) and all(isinstance(n, str) for n in corrections):
        names = corrections
    else:
        raise _Unreadable
    keys = {_SCORE_KEY.get(str(k), str(k)) for k in names}
    if not keys:
        raise _Unreadable
    return keys


def _label(row: dict) -> tuple[Optional[bool], Optional[str]]:
    """(correct, None) for a usable row, (None, skip reason) otherwise."""
    conf = row.get("confidence")
    if isinstance(conf, bool) or not isinstance(conf, (int, float)) or not math.isfinite(conf):
        return None, "invalid_confidence"
    if not 0.0 <= conf <= 1.0:
        return None, "invalid_confidence"
    if not row.get("field_name"):
        return None, "missing_field_name"
    decision = row.get("decision")
    if decision == "approve":
        return True, None
    if decision == "reject":
        return False, None
    if decision == "correct":
        try:
            return row["field_name"] not in _corrected_score_keys(row.get("corrections")), None
        except _Unreadable:
            return None, "unreadable_corrections"
    return None, "unknown_decision"


def label_rows(rows: list[dict]) -> tuple[pd.DataFrame, dict[str, int]]:
    """
    rows: one per (reviewed document, scored field) with keys document_id, decision,
    corrections, field_name, confidence. Returns the usable rows with a boolean
    `correct` column, and a count of skipped rows by reason.
    """
    kept, skipped = [], Counter()
    for row in rows:
        correct, reason = _label(row)
        if reason:
            skipped[reason] += 1
            continue
        kept.append({**{c: row.get(c) for c in _COLUMNS}, "correct": correct})
    df = pd.DataFrame(kept, columns=_COLUMNS + ["correct"])
    df["confidence"] = df["confidence"].astype(float)
    df["correct"] = df["correct"].astype(bool)
    return df, dict(skipped)


def _bucket_edges(edges: list[float]) -> list[float]:
    """Sorted, de-duplicated edges clamped to [0, 1] and always spanning it."""
    cleaned = sorted({min(max(float(e), 0.0), 1.0) for e in edges if _finite(e)} | {0.0, 1.0})
    return cleaned


def _finite(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def suggest_threshold(
    df: pd.DataFrame,
    target_accuracy: float = config.CALIBRATION_TARGET_ACCURACY,
    min_samples: int = config.CALIBRATION_MIN_SAMPLES,
) -> Optional[float]:
    """
    Lowest threshold t (0.50–0.99, step 0.01) such that critical-field scores ≥ t were
    correct at least target_accuracy of the time, on at least min_samples fields.
    None when no threshold qualifies.
    """
    critical = df[df["field_name"].isin(config.CRITICAL_FIELDS)]
    min_samples = max(int(min_samples), 1)
    for step in range(50, 100):
        t = step / 100
        above = critical[critical["confidence"] >= t]
        if len(above) >= min_samples and above["correct"].mean() >= target_accuracy:
            return t
    return None


def build_report(
    rows: list[dict],
    target_accuracy: float = config.CALIBRATION_TARGET_ACCURACY,
    min_samples: int = config.CALIBRATION_MIN_SAMPLES,
) -> CalibrationReport:
    df, skipped = label_rows(rows)
    notes: list[str] = []
    if skipped:
        notes.append(
            f"Left out {sum(skipped.values())} unusable review rows: "
            + ", ".join(f"{n} {reason}" for reason, n in sorted(skipped.items()))
        )
    base = dict(
        skipped_rows=skipped, current_auto_approve=config.CONFIDENCE_AUTO_APPROVE,
        target_accuracy=target_accuracy, min_samples=min_samples,
    )
    if df.empty:
        return CalibrationReport(
            reviewed_documents=0, scored_fields=0, buckets=[], fields=[],
            expected_calibration_error=None, suggested_auto_approve=None,
            notes=notes + ["No reviewed extractions with field scores yet."], **base,
        )

    edges = _bucket_edges(config.CALIBRATION_BUCKETS)
    df["bucket"] = pd.cut(df["confidence"], bins=edges, include_lowest=True, right=False)
    # right=False leaves 1.0 outside the last bin; fold it in.
    df.loc[df["confidence"] >= edges[-1], "bucket"] = df["bucket"].cat.categories[-1]

    grouped = df.groupby("bucket", observed=True)
    buckets = [
        BucketStats(
            bucket=f"{iv.left:.2f}–{iv.right:.2f}", samples=len(g),
            mean_confidence=round(float(g["confidence"].mean()), 4),
            accuracy=round(float(g["correct"].mean()), 4),
        )
        for iv, g in grouped
    ]
    ece = sum(len(g) * abs(g["confidence"].mean() - g["correct"].mean()) for _, g in grouped) / len(df)

    fields = [
        FieldStats(
            field=str(name), samples=len(g),
            mean_confidence=round(float(g["confidence"].mean()), 4),
            accuracy=round(float(g["correct"].mean()), 4),
        )
        for name, g in df.groupby("field_name")
    ]

    suggested = suggest_threshold(df, target_accuracy, min_samples)
    if suggested is None:
        notes.append(
            f"No threshold reaches {target_accuracy:.0%} accuracy on ≥{min_samples} critical-field "
            "samples; keep the current threshold and collect more reviews."
        )
    top = df[df["confidence"] >= config.CONFIDENCE_AUTO_APPROVE]
    if len(top) < min_samples:
        notes.append(
            f"Only {len(top)} reviewed scores ≥ {config.CONFIDENCE_AUTO_APPROVE}: auto-approved "
            "documents are not reviewed, so QA-sample some of them to measure that band."
        )

    return CalibrationReport(
        reviewed_documents=int(df["document_id"].nunique()),
        scored_fields=len(df),
        buckets=buckets,
        fields=fields,
        expected_calibration_error=round(float(ece), 4),
        suggested_auto_approve=suggested,
        notes=notes,
        **base,
    )


# Latest review of each document, joined to the field scores of the extraction it
# judged: the run recorded on the review, or for reviews written before that link
# existed, the latest successful run of that document made before the review.
CALIBRATION_ROWS_SQL = """
SELECT r.document_id, r.decision, r.corrections, f.field_name, f.confidence
FROM (
    SELECT DISTINCT ON (document_id)
           document_id, extraction_run_id, decision, corrections, reviewed_at
    FROM review_decisions
    WHERE $1::int IS NULL OR reviewed_at >= now() - make_interval(days => $1::int)
    ORDER BY document_id, reviewed_at DESC, id DESC
) r
JOIN LATERAL (
    SELECT e.id FROM extraction_runs e
    WHERE e.success AND (
        e.id = r.extraction_run_id
        OR (r.extraction_run_id IS NULL
            AND e.document_id = r.document_id AND e.created_at <= r.reviewed_at)
    )
    ORDER BY e.created_at DESC, e.id DESC
    LIMIT 1
) run ON TRUE
JOIN field_confidence_scores f
  ON f.extraction_run_id = run.id AND NOT f.is_null AND f.confidence IS NOT NULL
"""


async def load_rows(pool=None, since_days: Optional[int] = None) -> list[dict]:
    """Rows for build_report; since_days limits it to recent reviews."""
    if pool is None:
        from extraction_pipeline.storage.db import get_pool
        pool = await get_pool()
    records = await pool.fetch(CALIBRATION_ROWS_SQL, since_days)
    return [dict(r) for r in records]
