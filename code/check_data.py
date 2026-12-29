"""Sanity checks for Phase 1 data. Exit code 1 on any hard failure.

Run: /tmp/oscar_venv/bin/python code/check_data.py
"""
from __future__ import annotations

import difflib
import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
AS_OF = date(2026, 12, 29)
EXPECTED_NOMINEES = {2009: 10, 2010: 10, 2011: 9, 2012: 9, 2013: 9, 2014: 8, 2015: 8, 2016: 9, 2017: 9,
                     2018: 8, 2019: 9, 2020: 8, 2021: 10, 2022: 10, 2023: 10, 2024: 10, 2025: 10}

failures: list[str] = []


def fail(msg):
    failures.append(msg)
    print("  FAIL:", msg)


ds = pd.read_csv(DATA / "contenders_dataset.csv")
cut = pd.read_csv(DATA / "precursor_cutoffs.csv")
raw = pd.read_csv(DATA / "precursor_raw.csv")
src = json.loads((DATA / "sources.json").read_text())
feats = [c for c in ds.columns if c in set(cut["precursor"])]

print("== Per-year nominees / contenders ==")
print(f"{'year':>4} {'noms':>4} {'exp':>3} {'contenders':>10}  used precursors")
for y in range(2009, 2027):
    d = ds[ds.film_year == y]
    noms = int(d["is_best_picture_nominee"].sum()) if y < 2026 else None
    exp = EXPECTED_NOMINEES.get(y)
    used = cut[(cut.film_year == y) & cut.used_in_model.astype(bool)]["precursor"].tolist()
    print(f"{y:>4} {str(noms):>4} {str(exp):>3} {len(d):>10}  {len(used)}")
    if y < 2026 and noms != exp:
        fail(f"{y}: {noms} nominees in dataset, expected {exp}")
    if len(d) < 20:
        fail(f"{y}: only {len(d)} contenders")
    if y < 2026 and d["n_nominees_in_year"].iloc[0] != exp:
        fail(f"{y}: n_nominees_in_year mismatch")

print("\n== Nominees with no precursor signal (should be rare) ==")
nosig = ds[(ds.is_best_picture_nominee == 1) & (ds.n_group_a_honors == 0) & (ds.n_group_b_honors.fillna(0) == 0)]
print(nosig[["film_year", "canonical_title"]].to_string(index=False) if len(nosig) else "  none")

print("\n== Records per precursor per year (raw extraction) ==")
pv = raw.pivot_table(index="precursor", columns="film_year", values="title", aggfunc="count").fillna(0).astype(int)
print(pv.to_string())

print("\n== Date-cutoff audit ==")
used = cut[cut.used_in_model.astype(bool)]
viol = 0
for r in used.itertuples():
    a, n = date.fromisoformat(r.announcement_date), date.fromisoformat(r.oscar_nomination_date)
    if not a < n:
        viol += 1
        fail(f"leak: {r.precursor} {r.film_year} {a} >= {n}")
    if r.film_year == 2026 and a > AS_OF:
        viol += 1
        fail(f"2026 uses unannounced {r.precursor} ({a})")
print(f"  used rows: {len(used)}; violations: {viol}")
print(f"  used rows whose date was verified on the cited page: {int(used.date_verified_on_page.sum())}/{len(used)}")
unv = used[~used.date_verified_on_page.astype(bool)]
if len(unv):
    print("  unverified (curated) dates in use:")
    print(unv[["film_year", "precursor", "announcement_date", "source_url"]].to_string(index=False))
excl = cut[~cut.used_in_model.astype(bool) & (cut.group != "target") & (cut.n_films > 0)]
print("  excluded precursor-years with data:")
print(excl[["film_year", "precursor", "announcement_date", "oscar_nomination_date", "note"]].to_string(index=False))

# dataset NaN policy must match cutoffs
for r in cut[cut.group != "target"].itertuples():
    if r.precursor not in ds.columns:
        continue
    col = ds.loc[ds.film_year == r.film_year, r.precursor]
    if bool(r.used_in_model) and col.isna().any():
        fail(f"{r.precursor} {r.film_year} used but NaN in dataset")
    if not bool(r.used_in_model) and col.notna().any():
        fail(f"{r.precursor} {r.film_year} not used but has values in dataset")

print("\n== 2026 availability ==")
c26 = cut[(cut.film_year == 2026) & (cut.group != "target")]
print(c26[["precursor", "group", "announcement_date", "used_in_model", "n_films", "status"]].to_string(index=False))

print("\n== 2026 top contenders by Group A honours ==")
d26 = ds[ds.film_year == 2026].sort_values("n_group_a_honors", ascending=False)
a_cols = [c for c in feats if c in c26[c26.used_in_model.astype(bool)].precursor.tolist()]
print(d26[["canonical_title", "n_group_a_honors"] + a_cols].head(25).to_string(index=False))

print("\n== Possible unmerged duplicates (similar titles within a year) ==")
n_dup = 0
for y, g in ds.groupby("film_year"):
    ts = g["canonical_title"].tolist()
    for i, a in enumerate(ts):
        for b in ts[i + 1:]:
            if difflib.SequenceMatcher(None, a.lower(), b.lower()).ratio() > 0.85:
                print(f"  {y}: {a!r} ~ {b!r}")
                n_dup += 1
print("  none" if n_dup == 0 else f"  {n_dup} pairs (review)")

dups = ds.duplicated(["film_year", "canonical_title"]).sum()
if dups:
    fail(f"{dups} duplicate (film_year, canonical_title) rows")
print(f"\nsources.json pages: {len(src['pages'])}")
print("\nRESULT:", "OK" if not failures else f"{len(failures)} failure(s)")
sys.exit(1 if failures else 0)
