"""Acceptance tests for the 99th Academy Awards (2026 films) Best Picture nominee model."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PIPELINE_SCRIPT = REPO_ROOT / "code" / "run_pipeline.py"
PRED_TOP10_CSV = REPO_ROOT / "outputs" / "predictions_2026_top10.csv"
PRED_ALL_CSV = REPO_ROOT / "outputs" / "predictions_2026_all.csv"
BACKTEST_JSON = REPO_ROOT / "outputs" / "backtest_report.json"
CUTOFFS_CSV = REPO_ROOT / "data" / "precursor_cutoffs.csv"
RESULTS_MD = REPO_ROOT / "RESULTS.md"
CHARTS_DIR = REPO_ROOT / "outputs" / "charts"

AS_OF_DATE = date(2026, 12, 29)

FORBIDDEN_LEAKAGE_SUBSTRINGS = (
    "oscar_win",
    "oscar_nom",
    "best_picture_nom",
    "best_picture_win",
    "academy_award",
    "ceremony_result",
    "post_nom",
    "actual",
    "is_nominee",
    "target",
    "label",
)

REQUIRED_TEN_NOMINEE_ERA_YEARS = {2021, 2022, 2023, 2024, 2025}


@pytest.fixture(scope="session")
def pipeline_outputs():
    assert PIPELINE_SCRIPT.exists(), f"Missing pipeline script: {PIPELINE_SCRIPT}"
    result = subprocess.run(
        [sys.executable, str(PIPELINE_SCRIPT)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, (
        f"Pipeline exited with {result.returncode}\n"
        f"STDOUT:\n{result.stdout[-2000:]}\nSTDERR:\n{result.stderr[-2000:]}"
    )
    assert PRED_TOP10_CSV.exists(), f"Missing {PRED_TOP10_CSV}"
    assert PRED_ALL_CSV.exists(), f"Missing {PRED_ALL_CSV}"
    assert BACKTEST_JSON.exists(), f"Missing {BACKTEST_JSON}"

    top10 = pd.read_csv(PRED_TOP10_CSV)
    all_preds = pd.read_csv(PRED_ALL_CSV)
    with BACKTEST_JSON.open("r", encoding="utf-8") as f:
        report = json.load(f)
    return report, top10, all_preds


def test_predictions_top10_valid(pipeline_outputs):
    _, top10, all_preds = pipeline_outputs
    assert len(top10) == 10, f"Expected exactly 10 predicted nominees, got {len(top10)}"
    assert {"rank", "title", "nomination_probability"}.issubset(top10.columns), (
        f"Missing required columns in {PRED_TOP10_CSV}: {top10.columns.tolist()}"
    )
    assert top10["title"].notna().all() and (top10["title"].astype(str).str.strip() != "").all()
    assert top10["title"].nunique() == 10, "Duplicate titles in top-10 predictions"
    assert list(top10["rank"]) == list(range(1, 11)), "Rank column must be 1..10"

    probs = top10["nomination_probability"].astype(float)
    assert probs.notna().all() and probs.apply(math.isfinite).all()
    assert ((probs >= 0.0) & (probs <= 1.0)).all(), "Probabilities must be in [0, 1]"
    assert probs.is_monotonic_decreasing, "Top-10 predictions must be sorted descending by probability"

    assert len(all_preds) >= 20, f"Expected >= 20 eligible 2026 contenders, got {len(all_preds)}"
    all_probs = all_preds["nomination_probability"].astype(float)
    assert ((all_probs >= 0.0) & (all_probs <= 1.0)).all()
    assert all_probs.is_monotonic_decreasing
    assert list(all_preds["title"].head(10)) == list(top10["title"]), (
        "Top 10 of predictions_2026_all.csv must match predictions_2026_top10.csv"
    )


def test_backtest_report_complete(pipeline_outputs):
    report, _, _ = pipeline_outputs
    assert report.get("as_of_date") == "2026-12-29"

    years = report.get("backtest_years", [])
    assert isinstance(years, list) and len(years) >= 10, (
        f"Expected at least 10 backtest years, got {len(years)}"
    )
    assert REQUIRED_TEN_NOMINEE_ERA_YEARS.issubset(set(years)), (
        f"Backtest must cover 2021-2025 film years; got {years}"
    )

    models = report.get("models", {})
    assert isinstance(models, dict) and len(models) >= 4, (
        f"Expected at least 4 compared models, got {list(models.keys())}"
    )
    selected = report.get("selected_model")
    assert selected in models, f"selected_model={selected!r} not in models {list(models.keys())}"

    required_summary_keys = {
        "mean_hits_at_k",
        "mean_precision_at_k",
        "mean_recall_at_k",
        "mean_ndcg_at_k",
        "mean_brier_score",
        "mean_log_loss",
    }
    for name, m in models.items():
        summary = m.get("summary", {})
        missing = required_summary_keys - set(summary.keys())
        assert not missing, f"Model {name} missing summary metrics: {missing}"
        for k in required_summary_keys:
            v = float(summary[k])
            assert math.isfinite(v), f"Model {name} metric {k} is not finite: {v}"
        assert 0.0 <= summary["mean_brier_score"] <= 1.0
        assert 0.0 <= summary["mean_ndcg_at_k"] <= 1.0

        per_year = m.get("per_year", {})
        assert set(map(int, per_year.keys())) == set(years), (
            f"Model {name} per_year keys do not match backtest_years"
        )
        for yr_str, yr_metrics in per_year.items():
            assert "hits" in yr_metrics and "n_nominees" in yr_metrics
            assert 0 <= yr_metrics["hits"] <= yr_metrics["n_nominees"]

    ablations = report.get("ablations", {})
    assert isinstance(ablations, dict) and len(ablations) >= 3, (
        f"Expected >= 3 precursor-group ablations, got {list(ablations.keys())}"
    )

    avail = report.get("precursor_availability_2026", {})
    assert isinstance(avail, dict)
    assert len(avail.get("announced", [])) >= 3, "Must list announced 2026 precursors"
    assert len(avail.get("pending", [])) >= 3, "Must list pending Jan 2027 precursors"


def test_no_post_nomination_leakage(pipeline_outputs):
    report, _, _ = pipeline_outputs
    feat_cols = report.get("feature_columns", [])
    assert isinstance(feat_cols, list) and len(feat_cols) >= 5, (
        "backtest_report.json must expose non-empty feature_columns"
    )
    for col in feat_cols:
        low = str(col).lower()
        for tok in FORBIDDEN_LEAKAGE_SUBSTRINGS:
            assert tok not in low, f"Potential leakage feature column: {col!r} matches {tok!r}"

    assert CUTOFFS_CSV.exists(), f"Missing precursor cutoff audit file: {CUTOFFS_CSV}"
    cutoffs = pd.read_csv(CUTOFFS_CSV)
    required_cols = {"film_year", "precursor", "announcement_date", "oscar_nomination_date", "used_in_model"}
    assert required_cols.issubset(cutoffs.columns), (
        f"precursor_cutoffs.csv missing columns: {required_cols - set(cutoffs.columns)}"
    )

    used = cutoffs[cutoffs["used_in_model"].astype(bool)].copy()
    assert len(used) >= 20, "precursor_cutoffs.csv must audit precursor dates across backtest years"

    backtest_years = set(report["backtest_years"])
    audited_years = set(used["film_year"].astype(int))
    assert backtest_years.issubset(audited_years), (
        f"Missing cutoff audit rows for years: {backtest_years - audited_years}"
    )

    for _, row in used.iterrows():
        ann = date.fromisoformat(str(row["announcement_date"])[:10])
        nom = date.fromisoformat(str(row["oscar_nomination_date"])[:10])
        assert ann < nom, (
            f"Leakage detected: {row['precursor']} for {row['film_year']} "
            f"announced {ann} >= Oscar nominations {nom}"
        )
        if int(row["film_year"]) == 2026:
            assert ann <= AS_OF_DATE, (
                f"2026 forecast uses unannounced precursor {row['precursor']} ({ann} > {AS_OF_DATE})"
            )


def test_results_doc_and_charts(pipeline_outputs):
    _, top10, _ = pipeline_outputs
    assert RESULTS_MD.exists(), f"Missing {RESULTS_MD}"
    text = RESULTS_MD.read_text(encoding="utf-8")
    assert len(text) >= 1500, "RESULTS.md is too short for a blog-ready results write-up"
    for title in top10["title"].head(5):
        assert title in text, f"Top predicted nominee {title!r} missing from RESULTS.md"

    assert CHARTS_DIR.exists(), f"Missing charts directory: {CHARTS_DIR}"
    pngs = sorted(CHARTS_DIR.glob("*.png"))
    assert len(pngs) >= 2, f"Expected at least 2 PNG charts in {CHARTS_DIR}, found {len(pngs)}"
    for p in pngs:
        raw = p.read_bytes()
        assert len(raw) > 5000 and raw[:8] == b"\x89PNG\r\n\x1a\n", f"Invalid PNG chart: {p}"
