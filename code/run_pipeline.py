"""Phase 2: modeling, LOYO backtests, ablations, charts and RESULTS.md.

Fully offline and deterministic. Inputs (cached by Phase 1):
    data/contenders_dataset.csv
    data/precursor_cutoffs.csv
Outputs:
    outputs/predictions_2026_top10.csv
    outputs/predictions_2026_all.csv
    outputs/backtest_report.json
    outputs/charts/*.png
    RESULTS.md

Run:  /tmp/oscar_venv/bin/python code/run_pipeline.py
"""

from __future__ import annotations

import json
import os
import warnings
from pathlib import Path

os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import ExtraTreesClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

try:
    from lightgbm import LGBMClassifier

    HAVE_LGBM = True
except Exception:  # pragma: no cover - fallback if lightgbm missing
    from sklearn.ensemble import HistGradientBoostingClassifier

    HAVE_LGBM = False

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "outputs"
CHARTS = OUT / "charts"

AS_OF_DATE = "2026-12-29"
OSCAR_NOM_DATE_2026 = "2027-01-21"
FORECAST_YEAR = 2026
SEED = 42

# --------------------------------------------------------------------------------------
# Feature definitions
# --------------------------------------------------------------------------------------
GROUP_A = [
    "gg_drama_nom", "gg_comedy_nom", "cca_picture_nom", "afi_top10", "nbr_best_film",
    "nbr_top10", "nyfcc_best_film", "lafca_best_film", "gotham_feature_nom",
    "cannes_palme_dor", "cannes_grand_prix", "venice_golden_lion", "tiff_peoples_choice",
    "tiff_peoples_choice_runner_up",
]
GROUP_B = ["pga_nom", "dga_nom", "sag_ensemble_nom", "wga_original_nom", "wga_adapted_nom",
           "bafta_film_nom"]

ENG_A = ["a_count", "a_major4", "a_critics_best", "a_festival_prizes", "a_gg_any",
         "a_share_in_year", "a_rank_pct_in_year"]
ENG_B = ["b_count", "b_wga_any", "ab_count", "ab_share_in_year"]

PRETTY = {
    "gg_drama_nom": "Golden Globe (Drama)", "gg_comedy_nom": "Golden Globe (Comedy/Musical)",
    "cca_picture_nom": "Critics Choice", "afi_top10": "AFI Top 10", "nbr_best_film": "NBR Best Film",
    "nbr_top10": "NBR Top 10", "nyfcc_best_film": "NYFCC Best Film",
    "lafca_best_film": "LAFCA Best Film", "gotham_feature_nom": "Gotham Best Feature",
    "cannes_palme_dor": "Cannes Palme d'Or", "cannes_grand_prix": "Cannes Grand Prix",
    "venice_golden_lion": "Venice Golden Lion", "tiff_peoples_choice": "TIFF People's Choice",
    "tiff_peoples_choice_runner_up": "TIFF People's Choice runner-up",
    "pga_nom": "PGA", "dga_nom": "DGA", "sag_ensemble_nom": "SAG / Actor Awards ensemble",
    "wga_original_nom": "WGA Original", "wga_adapted_nom": "WGA Adapted", "bafta_film_nom": "BAFTA Best Film",
}
BADGE = {
    "gg_drama_nom": "GG", "gg_comedy_nom": "GG", "cca_picture_nom": "CCA", "afi_top10": "AFI",
    "nbr_best_film": "NBR★", "nbr_top10": "NBR", "nyfcc_best_film": "NYFCC", "lafca_best_film": "LAFCA",
    "gotham_feature_nom": "Gotham", "cannes_palme_dor": "Palme", "cannes_grand_prix": "Cannes GP",
    "venice_golden_lion": "Lion", "tiff_peoples_choice": "TIFF", "tiff_peoples_choice_runner_up": "TIFF-RU",
}

# Raw-precursor groups for ablations (engineered summaries are rebuilt from what remains).
ABLATION_GROUPS_A = {
    "Critics Choice": ["cca_picture_nom"],
    "Golden Globes": ["gg_drama_nom", "gg_comedy_nom"],
    "AFI Top 10": ["afi_top10"],
    "NBR": ["nbr_best_film", "nbr_top10"],
    "Festivals (Cannes+Venice+TIFF)": ["cannes_palme_dor", "cannes_grand_prix", "venice_golden_lion",
                                       "tiff_peoples_choice", "tiff_peoples_choice_runner_up"],
    "Critics Circles+Gotham": ["nyfcc_best_film", "lafca_best_film", "gotham_feature_nom"],
}
ABLATION_GROUPS_B = {
    "PGA": ["pga_nom"],
    "DGA": ["dga_nom"],
    "SAG": ["sag_ensemble_nom"],
    "WGA": ["wga_original_nom", "wga_adapted_nom"],
    "BAFTA": ["bafta_film_nom"],
}

# Categorical palette (validated reference instance, fixed order) + text inks.
C_BLUE, C_ORANGE, C_AQUA, C_YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


# --------------------------------------------------------------------------------------
# Data loading & leakage-safe masking
# --------------------------------------------------------------------------------------
def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(DATA / "contenders_dataset.csv")
    cut = pd.read_csv(DATA / "precursor_cutoffs.csv")
    cut["used_in_model"] = cut["used_in_model"].astype(str).str.lower().isin(["true", "1"])

    # Mask any precursor/year flagged used_in_model=False in the cutoff audit
    # (e.g. BAFTA 2025, WGA 2022/2023/2025 announced on/after Oscar nominations; 2026 Group B pending).
    for _, r in cut[~cut["used_in_model"]].iterrows():
        if r["precursor"] in GROUP_A + GROUP_B:
            df.loc[df["film_year"] == r["film_year"], r["precursor"]] = np.nan
    # Any Group B for the forecast year is pending regardless.
    df.loc[df["film_year"] == FORECAST_YEAR, GROUP_B] = np.nan
    df[GROUP_A + GROUP_B] = df[GROUP_A + GROUP_B].astype(float).fillna(0.0)
    df = df.rename(columns={"is_best_picture_nominee": "y"})
    return df, cut


def engineer(df: pd.DataFrame, a_cols: list[str], b_cols: list[str]) -> pd.DataFrame:
    """Build summary features from the (possibly ablated) raw precursor columns.

    All within-year normalizations use only precursor features of the same film year,
    never outcomes, so they are available at forecast time.
    """
    X = df[a_cols + b_cols].copy()
    s = lambda cols: df[[c for c in cols if c in a_cols + b_cols]].sum(axis=1) if any(
        c in a_cols + b_cols for c in cols) else pd.Series(0.0, index=df.index)
    gg_any = s(["gg_drama_nom", "gg_comedy_nom"]).clip(upper=1)
    X["a_count"] = df[a_cols].sum(axis=1) if a_cols else 0.0
    X["a_major4"] = gg_any + s(["cca_picture_nom", "afi_top10", "nbr_top10"])
    X["a_critics_best"] = s(["nbr_best_film", "nyfcc_best_film", "lafca_best_film"])
    X["a_festival_prizes"] = s(["cannes_palme_dor", "cannes_grand_prix", "venice_golden_lion",
                                "tiff_peoples_choice", "tiff_peoples_choice_runner_up"])
    X["a_gg_any"] = gg_any
    yr = df["film_year"]
    tot = X["a_count"].groupby(yr).transform("sum").replace(0, 1)
    X["a_share_in_year"] = X["a_count"] / tot
    X["a_rank_pct_in_year"] = X["a_count"].groupby(yr).rank(pct=True, method="average")
    if b_cols:
        X["b_count"] = df[b_cols].sum(axis=1)
        X["b_wga_any"] = s(["wga_original_nom", "wga_adapted_nom"]).clip(upper=1)
        X["ab_count"] = X["a_count"] + X["b_count"]
        tot2 = X["ab_count"].groupby(yr).transform("sum").replace(0, 1)
        X["ab_share_in_year"] = X["ab_count"] / tot2
    return X.astype(float)


# --------------------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------------------
def count_col(X: pd.DataFrame) -> str:
    return "ab_count" if "ab_count" in X.columns else "a_count"


def fit_predict(model: str, Xtr: pd.DataFrame, ytr: np.ndarray, Xte: pd.DataFrame) -> np.ndarray:
    if model == "precursor_count_baseline":
        c = count_col(Xtr)
        lr = LogisticRegression(C=1e4, max_iter=2000)  # ~unpenalized 1-D Platt calibration of the count
        lr.fit(Xtr[[c]].values, ytr)
        return lr.predict_proba(Xte[[c]].values)[:, 1]
    if model == "logistic_l2":
        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000))
        m.fit(Xtr.values, ytr)
        return m.predict_proba(Xte.values)[:, 1]
    if model == "extra_trees":
        m = ExtraTreesClassifier(n_estimators=300, max_depth=4, min_samples_leaf=5,
                                 max_features=0.5, random_state=SEED, n_jobs=1)
        m.fit(Xtr.values, ytr)
        return m.predict_proba(Xte.values)[:, 1]
    if model == "lightgbm":
        if HAVE_LGBM:
            m = LGBMClassifier(n_estimators=150, learning_rate=0.03, max_depth=3, num_leaves=7,
                               min_child_samples=15, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.8, reg_lambda=2.0, random_state=SEED,
                               n_jobs=1, deterministic=True, force_col_wise=True, verbose=-1)
        else:  # pragma: no cover
            m = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.03, max_iter=150,
                                               min_samples_leaf=15, l2_regularization=2.0,
                                               random_state=SEED)
        m.fit(Xtr, ytr)
        return m.predict_proba(Xte)[:, 1]
    if model == "blend":
        parts = [fit_predict(p, Xtr, ytr, Xte) for p in BLEND_PARTS]
        return np.mean(parts, axis=0)
    raise ValueError(model)


BASE_MODELS = ["precursor_count_baseline", "logistic_l2", "extra_trees", "lightgbm"]
BLEND_PARTS = ["logistic_l2", "lightgbm", "extra_trees"]
MODELS = BASE_MODELS + ["blend"]


# --------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------
def year_metrics(y: np.ndarray, p: np.ndarray, k: int) -> dict:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    order = np.argsort(-p, kind="mergesort")
    top = order[:k]
    hits = int(y[top].sum())
    gains = y[order[:k]] / np.log2(np.arange(2, k + 2))
    ideal = (1.0 / np.log2(np.arange(2, k + 2)))[: int(min(k, y.sum()))].sum()
    return {
        "n_nominees": int(k),
        "n_contenders": int(len(y)),
        "hits": hits,
        "precision_at_k": hits / k,
        "recall_at_k": hits / max(int(y.sum()), 1),
        "ndcg_at_k": float(gains.sum() / ideal) if ideal > 0 else 0.0,
        "brier_score": float(np.mean((p - y) ** 2)),
        "log_loss": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
    }


def summarize(per_year: dict, years: list[int]) -> dict:
    rows = [per_year[str(y)] for y in years]
    keys = ["hits", "precision_at_k", "recall_at_k", "ndcg_at_k", "brier_score", "log_loss"]
    out = {}
    for k in keys:
        name = "mean_hits_at_k" if k == "hits" else f"mean_{k}"
        out[name] = round(float(np.mean([r[k] for r in rows])), 4)
    out["total_hits"] = int(sum(r["hits"] for r in rows))
    out["total_nominees"] = int(sum(r["n_nominees"] for r in rows))
    out["n_years"] = len(rows)
    return out


def loyo(df: pd.DataFrame, X: pd.DataFrame, model: str, years: list[int]) -> tuple[dict, pd.Series]:
    oof = pd.Series(np.nan, index=df.index)
    per_year = {}
    for yr in years:
        tr = (df["film_year"] != yr) & (df["film_year"] < FORECAST_YEAR)
        te = df["film_year"] == yr
        p = fit_predict(model, X[tr], df.loc[tr, "y"].values.astype(int), X[te])
        oof[te] = p
        k = int(df.loc[te, "n_nominees_in_year"].iloc[0])
        m = year_metrics(df.loc[te, "y"].values.astype(int), p, k)
        per_year[str(yr)] = {k2: (round(v, 4) if isinstance(v, float) else v) for k2, v in m.items()}
    return per_year, oof


def regime_features(df: pd.DataFrame, regime: str, drop: list[str] | None = None) -> pd.DataFrame:
    drop = set(drop or [])
    a = [c for c in GROUP_A if c not in drop]
    b = [c for c in GROUP_B if c not in drop] if regime == "full_pre_nomination" else []
    return engineer(df, a, b)


def select_model(models: dict) -> str:
    def key(name):
        s = models[name]["summary"]
        return (-round(s["mean_hits_at_k"], 2), -round(s["mean_ndcg_at_k"], 3), s["mean_brier_score"])
    return sorted(models, key=key)[0]


# --------------------------------------------------------------------------------------
# Charts
# --------------------------------------------------------------------------------------
def style_axes(ax, grid_axis="x"):
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=INK2, length=0, labelsize=9.5)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def header(fig, title, subtitle, source):
    fig.text(0.015, 0.975, title, fontsize=15, fontweight="bold", color=INK, va="top")
    fig.text(0.015, 0.928, subtitle, fontsize=10.5, color=INK2, va="top")
    fig.text(0.015, 0.015, source, fontsize=8, color=INK2, va="bottom")


def chart_predictions(pred: pd.DataFrame, path: Path, model_name: str):
    top = pred.head(15).iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(11, 7.6), dpi=200)
    fig.subplots_adjust(left=0.30, right=0.97, top=0.86, bottom=0.10)
    colors = [C_BLUE if r <= 10 else "#9dc8f7" for r in top["rank"]]
    ax.barh(np.arange(len(top)), top["nomination_probability"], color=colors, height=0.68)
    ax.set_yticks(np.arange(len(top)))
    ax.set_yticklabels([f"{r}. {t}" for r, t in zip(top["rank"], top["title"])], fontsize=10, color=INK)
    ax.set_xlim(0, 1.32)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    style_axes(ax)
    for i, r in top.iterrows():
        p = r["nomination_probability"]
        ax.text(p + 0.012, i, f"{p:.0%}", va="center", fontsize=9, color=INK, fontweight="bold")
        ax.text(1.06, i, r["precursor_badges"], va="center", fontsize=7.6, color=INK2)
    cut_y = len(top) - 10 - 0.5
    ax.axhline(cut_y, color=INK, linestyle=(0, (4, 3)), linewidth=1)
    ax.text(1.04, cut_y - 0.12, "▲ predicted field of 10   ▼ bubble", fontsize=8.5, color=INK, ha="right",
            va="top", bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax.text(1.06, len(top) - 0.35, "Dec-29 precursors", fontsize=8.5, color=INK2, fontweight="bold")
    ax.set_xlabel("Out-of-sample-calibrated probability of a Best Picture nomination", color=INK2, fontsize=9.5)
    header(fig, "2026 Best Picture: who makes the field of 10?",
           f"Top 15 contenders as of Dec 29, 2026 · model: {model_name} · Group A (pre-January) precursors only",
           "Source: Wikipedia precursor pages (GG, CCA, AFI, NBR, NYFCC, LAFCA, Gotham, Cannes, Venice, TIFF); "
           "trained on 2009–2025 film years. NBR★ = NBR Best Film. Oscar nominations: Jan 21, 2027.")
    fig.savefig(path, dpi=200)
    plt.close(fig)


def chart_hits(years, sel_py, full_py, base_py, path: Path, sel_name, full_name):
    fig, ax = plt.subplots(figsize=(12, 6.2), dpi=200)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.80, bottom=0.17)
    x = np.arange(len(years))
    w = 0.26
    series = [(base_py, "Precursor-count baseline (Dec 29)", C_AQUA, -w),
              (sel_py, f"Selected Dec-29 model ({sel_name})", C_BLUE, 0),
              (full_py, f"Full pre-nomination model ({full_name})", C_ORANGE, w)]
    for py, lab, col, off in series:
        ax.bar(x + off, [py[str(y)]["hits"] for y in years], width=w - 0.03, color=col, label=lab)
    k = [sel_py[str(y)]["n_nominees"] for y in years]
    ax.scatter(x, k, marker="_", s=900, color=INK, linewidths=2, label="Actual field size (k)", zorder=5)
    ax.set_xticks(x)
    ax.set_xticklabels([str(y) for y in years], fontsize=9.5)
    ax.set_ylim(0, 11.2)
    ax.set_yticks(range(0, 11, 2))
    ax.set_ylabel("Nominees correctly in top-k", color=INK2, fontsize=9.5)
    style_axes(ax, "y")
    ax.legend(loc="upper left", bbox_to_anchor=(0, 1.10), ncol=4, frameon=False, fontsize=9, labelcolor=INK)
    ax.axvspan(11.5, 16.5, color="#f4f4f4", zorder=0)
    ax.text(14, 10.75, "10-nominee era (2021–2025)", ha="center", fontsize=8.5, color=INK2)
    header(fig, "Backtest: how many real Best Picture nominees each model's top-k caught",
           "Leave-one-year-out, film years 2009–2025 · k = actual number of nominees that year",
           "Source: Wikipedia precursor & Academy Awards pages. Dec-29 regime uses only precursors announced by "
           "late December; full regime adds PGA/DGA/SAG/WGA/BAFTA (masked where announced after Oscar noms).")
    fig.savefig(path, dpi=200)
    plt.close(fig)


def chart_ablations(abl: dict, path: Path, sel_name: str):
    a_rows = [(k[len("as_of_dec29: drop "):], v) for k, v in abl.items() if k.startswith("as_of_dec29: drop ")]
    b_rows = [(k[len("full_pre_nomination: drop "):], v) for k, v in abl.items()
              if k.startswith("full_pre_nomination: drop ")]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.2), dpi=200,
                             gridspec_kw={"height_ratios": [len(a_rows), len(b_rows)]})
    fig.subplots_adjust(left=0.20, right=0.97, top=0.85, bottom=0.10, hspace=0.35, wspace=0.12)
    metrics = [("delta_mean_hits_at_k", "Δ mean hits / year", C_BLUE),
               ("delta_mean_brier_score", "Δ Brier ×1000 (+ = worse)", C_ORANGE)]
    for r, (rows, regime) in enumerate([(a_rows, "Dec-29 regime"), (b_rows, "Full pre-nomination")]):
        labels = [n for n, _ in rows]
        for c, (mk, mlab, col) in enumerate(metrics):
            ax = axes[r, c]
            vals = np.array([v[mk] for _, v in rows]) * (1000 if "brier" in mk else 1)
            ax.barh(np.arange(len(rows)), vals, color=col, height=0.6)
            ax.axvline(0, color=AXIS, linewidth=1)
            ax.set_yticks(np.arange(len(rows)))
            ax.set_yticklabels(labels if c == 0 else [], fontsize=9.5, color=INK)
            ax.invert_yaxis()
            style_axes(ax)
            lim = max(np.abs(vals).max() * 1.35, 0.15 if "hits" in mk else 1.0)
            ax.set_xlim(-lim, lim)
            for i, v in enumerate(vals):
                ax.text(v + (lim * 0.03 if v >= 0 else -lim * 0.03), i, f"{v:+.2f}", va="center",
                        ha="left" if v >= 0 else "right", fontsize=8.5, color=INK)
            ax.set_title(f"{regime} · {mlab}", fontsize=10, color=INK, loc="left")
    header(fig, "Which precursors carry the signal? Leave-one-group-out ablations",
           f"Change vs. the full feature set when a group is removed · model: {sel_name} · LOYO 2009–2025 "
           "· negative hits / positive Brier = group was helping",
           "Source: Wikipedia precursor pages; 17 leave-one-year-out folds per ablation.")
    fig.savefig(path, dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------------------------
# RESULTS.md
# --------------------------------------------------------------------------------------
def fmt_table(rows: list[list], header_row: list[str]) -> str:
    out = ["| " + " | ".join(header_row) + " |", "|" + "|".join(["---"] * len(header_row)) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def write_results(report, pred, misses, path: Path):
    sel = report["selected_model"]
    full_sel = report["full_pre_nomination"]["selected_model"]
    A = report["models"]
    F = report["full_pre_nomination"]["models"]
    era_a = report["ten_nominee_era_summary"]["as_of_dec29"]
    era_f = report["ten_nominee_era_summary"]["full_pre_nomination"]

    top10_rows = [[int(r["rank"]), f"**{r['title']}**", f"{r['nomination_probability']:.0%}",
                   int(r["n_group_a_precursors"]), r["precursor_summary"]] for _, r in pred.head(10).iterrows()]
    bubble_rows = [[int(r["rank"]), r["title"], f"{r['nomination_probability']:.0%}",
                    int(r["n_group_a_precursors"]), r["precursor_summary"]] for _, r in pred.iloc[10:15].iterrows()]

    def mrow(name, src, era):
        s, e = src[name]["summary"], era[name]
        return [f"`{name}`" + (" ✅" if name in (sel, full_sel) and src is (A if name == sel else F) else ""),
                f"{s['mean_hits_at_k']:.2f}", f"{s['mean_precision_at_k']:.1%}", f"{s['mean_ndcg_at_k']:.3f}",
                f"{s['mean_brier_score']:.4f}", f"{s['mean_log_loss']:.3f}",
                f"{e['mean_hits_at_k']:.2f} / 10", f"{e['mean_ndcg_at_k']:.3f}"]

    hdr = ["Model", "Mean hits@k (17 yrs)", "Precision@k", "NDCG@k", "Brier", "Log loss",
           "Hits, 2021–25", "NDCG, 2021–25"]
    tbl_a = fmt_table([mrow(m, A, era_a) for m in A], hdr)
    tbl_f = fmt_table([mrow(m, F, era_f) for m in F], hdr)

    sa, sf = A[sel]["summary"], F[full_sel]["summary"]
    ea, ef = era_a[sel], era_f[full_sel]
    jump_rows = [
        ["Mean hits@k, 2009–2025", f"{sa['mean_hits_at_k']:.2f}", f"{sf['mean_hits_at_k']:.2f}",
         f"{sf['mean_hits_at_k'] - sa['mean_hits_at_k']:+.2f}"],
        ["Total hits, 2009–2025", f"{sa['total_hits']}/{sa['total_nominees']}",
         f"{sf['total_hits']}/{sf['total_nominees']}", f"{sf['total_hits'] - sa['total_hits']:+d}"],
        ["Mean hits, 2021–2025 (of 10)", f"{ea['mean_hits_at_k']:.2f}", f"{ef['mean_hits_at_k']:.2f}",
         f"{ef['mean_hits_at_k'] - ea['mean_hits_at_k']:+.2f}"],
        ["Mean NDCG@k, 2009–2025", f"{sa['mean_ndcg_at_k']:.3f}", f"{sf['mean_ndcg_at_k']:.3f}",
         f"{sf['mean_ndcg_at_k'] - sa['mean_ndcg_at_k']:+.3f}"],
        ["Mean Brier, 2009–2025", f"{sa['mean_brier_score']:.4f}", f"{sf['mean_brier_score']:.4f}",
         f"{sf['mean_brier_score'] - sa['mean_brier_score']:+.4f}"],
    ]
    tbl_jump = fmt_table(jump_rows, ["Metric", f"Dec 29 ({sel})", f"Full pre-nom ({full_sel})", "Change"])

    abl = report["ablations"]
    abl_rows = [[k.split(": drop ")[0] if ": drop " in k else "comparison",
                 k.split(": drop ")[-1] if ": drop " in k else k,
                 f"{v['mean_hits_at_k']:.2f}", f"{v['delta_mean_hits_at_k']:+.2f}",
                 f"{v['delta_mean_ndcg_at_k']:+.3f}", f"{v['delta_mean_brier_score'] * 1000:+.2f}"]
                for k, v in abl.items()]
    tbl_abl = fmt_table(abl_rows, ["Regime", "Group dropped", "Mean hits", "Δ hits", "Δ NDCG", "Δ Brier ×1000"])

    a_drops = {k.split(": drop ")[1]: v for k, v in abl.items() if k.startswith("as_of_dec29: drop ")}
    b_drops = {k.split(": drop ")[1]: v for k, v in abl.items()
               if k.startswith("full_pre_nomination: drop ") and "all Group B" not in k}
    worst_a = min(a_drops, key=lambda g: (a_drops[g]["delta_mean_hits_at_k"], -a_drops[g]["delta_mean_brier_score"]))
    worst_b = min(b_drops, key=lambda g: (b_drops[g]["delta_mean_hits_at_k"], -b_drops[g]["delta_mean_brier_score"]))
    brier_a = max(a_drops, key=lambda g: a_drops[g]["delta_mean_brier_score"])
    brier_b = max(b_drops, key=lambda g: b_drops[g]["delta_mean_brier_score"])
    harmless_a = [g for g, v in a_drops.items() if v["delta_mean_hits_at_k"] >= 0]
    gb = abl["full_pre_nomination: drop all Group B (Group A only)"]
    if b_drops[worst_b]["delta_mean_hits_at_k"] < 0:
        b_hits_sentence = (f"**{worst_b}** is the single January group whose removal costs the most hits "
                           f"({b_drops[worst_b]['delta_mean_hits_at_k']:+.2f} per year).")
    else:
        b_hits_sentence = ("dropping any single January group (PGA, DGA, SAG, WGA or BAFTA) costs **no** "
                           "top-k hits; each removal is flat or slightly positive.")

    miss_rows = [[int(m["film_year"]), m["title"], int(m["oof_rank"]), int(m["k"]), f"{m['oof_prob']:.0%}",
                  m["precursors"] or "none"] for m in misses[:14]]
    tbl_miss = fmt_table(miss_rows, ["Film year", "Actual nominee", "Dec-29 model rank", "k", "P(nom)",
                                     "Dec-29 precursors"])
    n_zero = sum(1 for m in misses if m["n_a"] <= 1)

    bubble_names = ", ".join(f"*{t}*" for t in pred["title"].iloc[10:15])
    lock_names = ", ".join(f"*{t}*" for t in pred.loc[pred["nomination_probability"] >= 0.8, "title"])
    n_locks = int((pred["nomination_probability"] >= 0.8).sum())
    exp_n = pred["nomination_probability"].sum()

    md = f"""# Predicting the 2026 Best Picture Nominees with 14 December Precursors

*A data-science forecast for the 99th Academy Awards (2026 film year), as of **December 29, 2026**.
Nominations are announced **January 21, 2027**.*

## TL;DR

- Model: **`{sel}`**, picked by leave-one-year-out (LOYO) backtest out of five candidates, using only the
  precursors that are public by Dec 29.
- Backtest over 2009–2025: it got **{sa['mean_hits_at_k']:.2f} of k** nominees per year on average
  ({sa['total_hits']}/{sa['total_nominees']} overall), and **{ea['mean_hits_at_k']:.2f} of 10** in the
  ten-nominee era (2021–2025).
- Adding the January guild nominations (PGA, DGA, SAG, WGA, BAFTA) moves this to
  **{sf['mean_hits_at_k']:.2f}** ({ef['mean_hits_at_k']:.2f} of 10 in 2021–2025). So today's forecast
  has roughly **{max(sf['mean_hits_at_k'] - sa['mean_hits_at_k'], 0):.1f} more misses per year** than a
  forecast made the morning of nominations.
- {n_locks} films are at 80% or higher: {lock_names or 'none'}.

## The 2026 forecast: predicted 10 nominees

{fmt_table(top10_rows, ["Rank", "Film", "P(nomination)", "# Dec-29 precursors", "Precursors"])}

### On the bubble (#11–#15)

{fmt_table(bubble_rows, ["Rank", "Film", "P(nomination)", "# Dec-29 precursors", "Precursors"])}

The probabilities add up to **{exp_n:.1f}** across all {len(pred)} tracked contenders. A perfectly
calibrated model would sum to the real field size of 10. Each probability is a standalone estimate, not
forced to fit a ten-film field, which is why the top-10 ranking matters more than any single number.

![2026 predicted nominees](outputs/charts/2026_predicted_nominees.png)

## Timing: what we know on Dec 29, and what we don't yet

There are **{len(report['precursor_availability_2026']['announced'])} precursor signals** in the
cached data for 2026, all public before today:
Golden Globe Drama and Comedy/Musical nominations, Critics Choice Best Picture nominations, AFI Top 10,
National Board of Review (Best Film plus Top 10), NYFCC, LAFCA, the Gotham Best Feature nominations, the
Cannes Palme d'Or and Grand Prix, the Venice Golden Lion, and TIFF People's Choice (winner plus runner-up).

The strongest signals have **not** arrived yet: **PGA, DGA, SAG/Actor Awards ensemble, WGA and
BAFTA** nominations all come out in January, before the **Jan 21, 2027** Oscar nominations. The usual view is
that PGA is the closest thing to a dress rehearsal for the Best Picture field. The backtest below puts a
number on how much waiting for the guilds actually buys, and it turns out to be less than the usual view
suggests.

## How the model works

- **Data:** {report['n_training_rows']} contender-years (2009–2025) plus {len(pred)} 2026 contenders,
  pulled from cached Wikipedia pages (Phase 1). One row is one film that received at least one tracked
  precursor honor.
- **Features (Dec-29 regime):** the 14 Group A precursor flags plus engineered summaries: total
  Group A count, a "major-4" count (any Golden Globe, Critics Choice, AFI, NBR Top 10), critics-group Best
  Film count, festival prize count, any-Globe flag, and two within-year normalizations (the film's share of
  that year's precursor honors and its percentile rank). Strictly no Group B (January guild) features.
- **Full pre-nomination regime:** also includes PGA, DGA, SAG ensemble, WGA original/adapted and BAFTA
  Best Film. Any precursor whose announcement fell on or after that year's Oscar nominations is masked, per
  `data/precursor_cutoffs.csv`. In this dataset that covers BAFTA 2025 and WGA 2022, 2023 and 2025.
- **Backtest:** leave-one-year-out across all 17 film years. Each held-out year scores the top-*k*
  predictions against the real nominees, where *k* is that year's actual field size (10 in 2009–10 and
  2021–25; 8 or 9 in the 2011–2020 sliding-scale era).
- **Model selection:** objective and done on the Dec-29 regime only. The ranking is mean hits@k, then
  NDCG@k, then Brier score.

## Backtest: all models

### Dec-29 regime (what we can actually use today)

{tbl_a}

### Full pre-nomination regime (adds January guilds + BAFTA)

{tbl_f}

### The January jump

{tbl_jump}

An honest read: in this dataset the January guilds add **{sf['total_hits'] - sa['total_hits']:+d} correct
nominees over 17 seasons** to the hit count, and a much larger improvement in calibration (Brier
{sa['mean_brier_score']:.4f} → {sf['mean_brier_score']:.4f}). December precursors already pick out most of
the field, and the guilds mainly firm up the films the December precursors already favored. The
remaining misses are mostly films with no December signal at all (see *Blind spots*), and the guilds
rescue only some of them.

![Backtest hits by year](outputs/charts/backtest_hits_by_year.png)

With only a handful of binary precursors per film, every model lands within a few tenths of a hit of the others. A plain
count of precursors is a strong baseline, and the fancier models win mostly through better calibration
(Brier, log loss), not by ranking films very differently. With roughly 25 contenders and 9 or 10 nominees
per year, a single upset is worth 0.06 mean hits, so treat small gaps in the table as noise.

## Precursor ablations

Each row reruns the full LOYO backtest of the selected model with one precursor group removed (the summary
features are rebuilt without it).

{tbl_abl}

![Precursor ablations](outputs/charts/precursor_ablations.png)

Takeaways:

- **In December, {worst_a} is the group the model can least afford to lose** when measured by hits. By
  calibration, removing **{brier_a}** hurts the most.
  {('Removing ' + ', '.join(harmless_a) + ' costs no hits, which suggests those signals are mostly redundant with the rest of the December slate.') if harmless_a else 'Every group contributes at least some hits.'}
- **In the full season,** {b_hits_sentence} By calibration, **{brier_b}** is the January group the model
  leans on most. Dropping all of Group B changes mean hits by {gb['delta_mean_hits_at_k']:+.2f} and Brier by
  {gb['delta_mean_brier_score'] * 1000:+.1f}×10⁻³ for `{sel}`. The guilds overlap heavily (PGA, DGA and SAG
  usually agree with each other and with December's Globes and Critics Choice), so for this model most of
  their value shows up as **sharper probabilities rather than different top-k picks**. The bigger hit gain
  in the January jump table comes from switching to the best full-regime model (`{full_sel}`).
- These deltas come from 17 seasons. A change of ±0.06 hits is one film in one year, so read them as
  directional.

## Blind spots: where the December model misses

These are the actual nominees the Dec-29 model ranked outside the top *k* in its out-of-fold backtest,
sorted from biggest surprise down:

{tbl_miss}

{n_zero} of the {len(misses)} misses had **one or zero** December precursors. The model can't see these
films, and the pattern is consistent:

- **International and festival films that build late.** An Oscar campaign for a non-English film often
  takes off only after the guilds or BAFTA embrace it. The December awards that make up Group A
  (Globes, Critics Choice, AFI and the US critics groups) under-cover them. AFI, for example, only lists
  American films.
- **Box-office and populist surprises.** Big-studio hits can gain momentum with the broad Academy and
  the PGA while getting little traction from the critics groups and AFI.
- **Late releases and small-guild darlings.** Films released in late December, or championed mostly by
  actors' or writers' branches, show up first in SAG or WGA nominations, which this model can't use
  until January.

On the other side, a handful of films every year rack up December honors (especially Golden Globe
Comedy/Musical slots, which reward genre more than Academy taste) and then miss. That is the main
false-positive pattern to watch among this year's #8–#13.

## Reproducibility and the January re-run

Everything runs offline from cached data and is deterministic (fixed seeds, single-threaded fits):

```bash
/tmp/oscar_venv/bin/python code/run_pipeline.py      # regenerates outputs/ and this RESULTS.md
/tmp/oscar_venv/bin/pytest tests/test_oscar_model.py -v
```

Outputs: `outputs/predictions_2026_top10.csv`, `outputs/predictions_2026_all.csv`,
`outputs/backtest_report.json` (both regimes, per-year metrics, 2021–2025 summary, ablations) and the
three charts in `outputs/charts/`.

**January re-run (before Jan 21, 2027):** once PGA, DGA, SAG/Actor Awards, WGA and BAFTA announce their
nominations, refresh the Phase 1 data (`code/fetch_data.py`, then `code/extract.py`) so that the 2026 Group
B columns are filled in and `precursor_cutoffs.csv` marks them `used_in_model=True` with dates before
Jan 21. Then switch the forecast regime to `full_pre_nomination` (the `FORECAST_REGIME` constant in
`code/run_pipeline.py`). Based on the backtest, that update should add about
**{max(sf['mean_hits_at_k'] - sa['mean_hits_at_k'], 0):.1f} correct nominees** compared with this
December forecast.

*Caveats: 17 seasons is a small sample; the contender pool only includes films with at least one tracked
precursor, so a film with zero tracked honors can never be predicted; and Academy membership has changed
a lot since 2016, so older years may weigh less on current voting than the model assumes.*
"""
    path.write_text(md, encoding="utf-8")


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
FORECAST_REGIME = "as_of_dec29"


def main():
    np.random.seed(SEED)
    OUT.mkdir(exist_ok=True)
    CHARTS.mkdir(parents=True, exist_ok=True)
    df, cut = load_data()
    hist = df["film_year"] < FORECAST_YEAR
    years = sorted(int(y) for y in df.loc[hist, "film_year"].unique())
    ten_era = [y for y in years if 2021 <= y <= 2025]

    regimes = {}
    for regime in ["as_of_dec29", "full_pre_nomination"]:
        X = regime_features(df, regime)
        if regime == "as_of_dec29":
            assert not set(X.columns) & set(GROUP_B + ENG_B), "Group B leaked into Dec-29 regime"
        models, oofs = {}, {}
        for m in MODELS:
            py, oof = loyo(df, X, m, years)
            models[m] = {"summary": summarize(py, years), "per_year": py}
            oofs[m] = oof
            print(f"[{regime}] {m:26s} hits={models[m]['summary']['mean_hits_at_k']:.3f} "
                  f"ndcg={models[m]['summary']['mean_ndcg_at_k']:.3f} "
                  f"brier={models[m]['summary']['mean_brier_score']:.4f}")
        regimes[regime] = {"X": X, "models": models, "oofs": oofs, "selected": select_model(models),
                           "era": {m: summarize(models[m]["per_year"], ten_era) for m in models}}

    sel = regimes["as_of_dec29"]["selected"]
    full_sel = regimes["full_pre_nomination"]["selected"]
    print(f"Selected Dec-29 model: {sel}; best full-regime model: {full_sel}")

    # ---------------- Ablations (selected model) ----------------
    def abl_entry(regime, drop, ref):
        X = regime_features(df, regime, drop)
        py, _ = loyo(df, X, sel, years)
        s = summarize(py, years)
        return {"regime": regime, "dropped_features": drop, "n_features": X.shape[1],
                "mean_hits_at_k": s["mean_hits_at_k"], "mean_ndcg_at_k": s["mean_ndcg_at_k"],
                "mean_brier_score": s["mean_brier_score"], "mean_log_loss": s["mean_log_loss"],
                "delta_mean_hits_at_k": round(s["mean_hits_at_k"] - ref["mean_hits_at_k"], 4),
                "delta_mean_ndcg_at_k": round(s["mean_ndcg_at_k"] - ref["mean_ndcg_at_k"], 4),
                "delta_mean_brier_score": round(s["mean_brier_score"] - ref["mean_brier_score"], 5),
                "per_year_hits": {k: v["hits"] for k, v in py.items()}}

    ablations = {}
    ref_a = regimes["as_of_dec29"]["models"][sel]["summary"]
    ref_f_py, _ = loyo(df, regimes["full_pre_nomination"]["X"], sel, years)
    ref_f = summarize(ref_f_py, years)
    for g, cols in ABLATION_GROUPS_A.items():
        ablations[f"as_of_dec29: drop {g}"] = abl_entry("as_of_dec29", cols, ref_a)
    for g, cols in ABLATION_GROUPS_B.items():
        ablations[f"full_pre_nomination: drop {g}"] = abl_entry("full_pre_nomination", cols, ref_f)
    ablations["full_pre_nomination: drop all Group B (Group A only)"] = abl_entry(
        "full_pre_nomination", GROUP_B, ref_f)
    full_entry = {"regime": "full_pre_nomination", "dropped_features": [],
                  "n_features": regimes["full_pre_nomination"]["X"].shape[1],
                  "mean_hits_at_k": ref_f["mean_hits_at_k"], "mean_ndcg_at_k": ref_f["mean_ndcg_at_k"],
                  "mean_brier_score": ref_f["mean_brier_score"], "mean_log_loss": ref_f["mean_log_loss"],
                  "delta_mean_hits_at_k": 0.0, "delta_mean_ndcg_at_k": 0.0, "delta_mean_brier_score": 0.0,
                  "per_year_hits": {k: v["hits"] for k, v in ref_f_py.items()}}
    ablations["Full pre-nomination (reference)"] = full_entry

    # ---------------- 2026 forecast (Dec-29 regime, selected model) ----------------
    X = regimes[FORECAST_REGIME]["X"]
    fc = df["film_year"] == FORECAST_YEAR
    p = fit_predict(sel, X[hist], df.loc[hist, "y"].values.astype(int), X[fc])
    pred = df.loc[fc, ["canonical_title"] + GROUP_A].copy()
    pred["nomination_probability"] = np.round(p, 4)
    pred["n_group_a_precursors"] = X.loc[fc, "a_count"].astype(int).values
    pred["major4_count"] = X.loc[fc, "a_major4"].astype(int).values
    pred["precursor_summary"] = pred[GROUP_A].apply(
        lambda r: "; ".join(PRETTY[c] for c in GROUP_A if r[c] > 0), axis=1)
    def badges(r):
        b = list(dict.fromkeys(BADGE[c] for c in GROUP_A if r[c] > 0))
        if "NBR★" in b and "NBR" in b:
            b.remove("NBR")
        return " · ".join(b)

    pred["precursor_badges"] = pred[GROUP_A].apply(badges, axis=1)
    pred = pred.rename(columns={"canonical_title": "title"})
    pred = pred.sort_values(["nomination_probability", "n_group_a_precursors", "title"],
                            ascending=[False, False, True], kind="mergesort").reset_index(drop=True)
    pred.insert(0, "rank", np.arange(1, len(pred) + 1))
    pred["predicted_nominee"] = pred["rank"] <= 10
    cols = ["rank", "title", "nomination_probability", "predicted_nominee", "n_group_a_precursors",
            "major4_count", "precursor_summary"] + GROUP_A
    pred[cols].head(10).to_csv(OUT / "predictions_2026_top10.csv", index=False)
    pred[cols].to_csv(OUT / "predictions_2026_all.csv", index=False)

    # ---------------- Blind spots (OOF misses of the selected Dec-29 model) ----------------
    oof = regimes["as_of_dec29"]["oofs"][sel]
    misses = []
    for yr in years:
        d = df[df["film_year"] == yr].copy()
        d["p"] = oof[d.index]
        d["r"] = d["p"].rank(ascending=False, method="first").astype(int)
        k = int(d["n_nominees_in_year"].iloc[0])
        for _, r in d[(d["y"] == 1) & (d["r"] > k)].iterrows():
            misses.append({"film_year": yr, "title": r["canonical_title"], "oof_rank": int(r["r"]), "k": k,
                           "oof_prob": float(r["p"]), "n_a": int(r[GROUP_A].sum()),
                           "precursors": ", ".join(dict.fromkeys(BADGE[c] for c in GROUP_A if r[c] > 0))})
    misses.sort(key=lambda m: (m["oof_prob"], -m["oof_rank"]))

    # ---------------- Report ----------------
    c26 = cut[cut["film_year"] == FORECAST_YEAR]
    announced = sorted(c26.loc[c26["used_in_model"] & (c26["group"] == "A"), "precursor"].tolist())
    announced = sorted(set(announced) | {c for c in GROUP_A if df.loc[fc, c].sum() > 0})
    pending = sorted(c26.loc[(c26["group"] == "B") & ~c26["used_in_model"], "precursor"].tolist())
    feat_a = regimes["as_of_dec29"]["X"].columns.tolist()
    feat_f = regimes["full_pre_nomination"]["X"].columns.tolist()

    def strip(models):
        return {m: {"summary": v["summary"], "per_year": v["per_year"]} for m, v in models.items()}

    report = {
        "as_of_date": AS_OF_DATE,
        "forecast_film_year": FORECAST_YEAR,
        "oscar_nomination_date": OSCAR_NOM_DATE_2026,
        "regime": "as_of_dec29",
        "validation": "leave-one-year-out (LOYO); top-k with k = actual number of nominees that year",
        "backtest_years": years,
        "ten_nominee_era_years": ten_era,
        "n_training_rows": int(hist.sum()),
        "feature_columns": feat_a,
        "selected_model": sel,
        "selection_criterion": "max mean_hits_at_k, then max mean_ndcg_at_k, then min mean_brier_score "
                               "(as_of_dec29 regime)",
        "models": strip(regimes["as_of_dec29"]["models"]),
        "ten_nominee_era_summary": {
            "as_of_dec29": regimes["as_of_dec29"]["era"],
            "full_pre_nomination": regimes["full_pre_nomination"]["era"],
        },
        "full_pre_nomination": {
            "feature_columns": feat_f,
            "selected_model": full_sel,
            "models": strip(regimes["full_pre_nomination"]["models"]),
            "masking": "Group B values set to missing->0 for any film_year/precursor with used_in_model=False "
                       "in data/precursor_cutoffs.csv",
            "masked_precursor_years": sorted(
                f"{int(r.film_year)}:{r.precursor}" for r in cut[~cut["used_in_model"]].itertuples()
                if r.precursor in GROUP_B),
        },
        "dec29_vs_full_jump": {
            "selected_dec29_model": sel,
            "dec29_mean_hits_at_k": ref_a["mean_hits_at_k"],
            "full_same_model_mean_hits_at_k": ref_f["mean_hits_at_k"],
            "full_best_model": full_sel,
            "full_best_mean_hits_at_k": regimes["full_pre_nomination"]["models"][full_sel]["summary"]["mean_hits_at_k"],
        },
        "ablations": ablations,
        "precursor_availability_2026": {"announced": announced, "pending": pending},
        "blend_components": BLEND_PARTS,
        "historical_misses_selected_model": misses,
    }
    with (OUT / "backtest_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # ---------------- Charts & write-up ----------------
    chart_predictions(pred, CHARTS / "2026_predicted_nominees.png", sel)
    chart_hits(years, regimes["as_of_dec29"]["models"][sel]["per_year"],
               regimes["full_pre_nomination"]["models"][full_sel]["per_year"],
               regimes["as_of_dec29"]["models"]["precursor_count_baseline"]["per_year"],
               CHARTS / "backtest_hits_by_year.png", sel, full_sel)
    chart_ablations(ablations, CHARTS / "precursor_ablations.png", sel)
    write_results(report, pred, misses, ROOT / "RESULTS.md")
    print(pred[["rank", "title", "nomination_probability", "precursor_summary"]].head(15).to_string(index=False))


if __name__ == "__main__":
    main()
