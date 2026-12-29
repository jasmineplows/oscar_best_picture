# Predicting the 2026 Best Picture Nominees with 14 December Precursors

*A data-science forecast for the 99th Academy Awards (2026 film year), as of **December 29, 2026**.
Nominations are announced **January 21, 2027**.*

## TL;DR

- Model: **`blend`**, picked by leave-one-year-out (LOYO) backtest out of five candidates, using only the
  precursors that are public by Dec 29.
- Backtest over 2009–2025: it got **7.76 of k** nominees per year on average
  (132/156 overall), and **8.80 of 10** in the
  ten-nominee era (2021–2025).
- Adding the January guild nominations (PGA, DGA, SAG, WGA, BAFTA) moves this to
  **7.88** (8.80 of 10 in 2021–2025). So today's forecast
  has roughly **0.1 more misses per year** than a
  forecast made the morning of nominations.
- 6 films are at 80% or higher: *The Odyssey*, *Possible Love*, *La bola negra*, *Project Hail Mary*, *Wild Horse Nine*, *I Play Rocky*.

## The 2026 forecast: predicted 10 nominees

| Rank | Film | P(nomination) | # Dec-29 precursors | Precursors |
|---|---|---|---|---|
| 1 | **The Odyssey** | 97% | 4 | Golden Globe (Drama); Critics Choice; AFI Top 10; NBR Top 10 |
| 2 | **Possible Love** | 96% | 3 | Golden Globe (Drama); Critics Choice; LAFCA Best Film |
| 3 | **La bola negra** | 95% | 3 | Golden Globe (Drama); Critics Choice; TIFF People's Choice |
| 4 | **Project Hail Mary** | 89% | 5 | Golden Globe (Comedy/Musical); Critics Choice; AFI Top 10; NBR Best Film; NBR Top 10 |
| 5 | **Wild Horse Nine** | 87% | 4 | Golden Globe (Comedy/Musical); Critics Choice; AFI Top 10; NBR Top 10 |
| 6 | **I Play Rocky** | 85% | 5 | Golden Globe (Comedy/Musical); Critics Choice; AFI Top 10; NBR Top 10; TIFF People's Choice runner-up |
| 7 | **The Invite** | 77% | 4 | Golden Globe (Comedy/Musical); Critics Choice; AFI Top 10; Gotham Best Feature |
| 8 | **Fjord** | 52% | 2 | Golden Globe (Drama); Cannes Palme d'Or |
| 9 | **You Can See Everything** | 50% | 3 | Critics Choice; NBR Top 10; NYFCC Best Film |
| 10 | **Club Kid** | 48% | 3 | Golden Globe (Drama); NBR Top 10; Gotham Best Feature |

### On the bubble (#11–#15)

| Rank | Film | P(nomination) | # Dec-29 precursors | Precursors |
|---|---|---|---|---|
| 11 | Dune: Part Three | 43% | 2 | Critics Choice; AFI Top 10 |
| 12 | Elsinore | 43% | 2 | Critics Choice; AFI Top 10 |
| 13 | All of a Sudden | 40% | 1 | Golden Globe (Drama) |
| 14 | Obsession | 14% | 2 | Golden Globe (Comedy/Musical); AFI Top 10 |
| 15 | The Further Mis-Adventures of Cliff Booth | 10% | 2 | AFI Top 10; NBR Top 10 |

The probabilities add up to **9.9** across all 30 tracked contenders. A perfectly
calibrated model would sum to the real field size of 10. Each probability is a standalone estimate, not
forced to fit a ten-film field, which is why the top-10 ranking matters more than any single number.

![2026 predicted nominees](outputs/charts/2026_predicted_nominees.png)

## Timing: what we know on Dec 29, and what we don't yet

There are **14 precursor signals** in the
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

- **Data:** 441 contender-years (2009–2025) plus 30 2026 contenders,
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

| Model | Mean hits@k (17 yrs) | Precision@k | NDCG@k | Brier | Log loss | Hits, 2021–25 | NDCG, 2021–25 |
|---|---|---|---|---|---|---|---|
| `precursor_count_baseline` | 7.47 | 80.9% | 0.852 | 0.1024 | 0.359 | 8.60 / 10 | 0.906 |
| `logistic_l2` | 7.71 | 83.7% | 0.886 | 0.0819 | 0.280 | 8.60 / 10 | 0.906 |
| `extra_trees` | 7.47 | 81.3% | 0.868 | 0.0866 | 0.291 | 8.20 / 10 | 0.881 |
| `lightgbm` | 7.71 | 83.7% | 0.884 | 0.0865 | 0.292 | 8.80 / 10 | 0.920 |
| `blend` ✅ | 7.76 | 84.3% | 0.888 | 0.0834 | 0.282 | 8.80 / 10 | 0.920 |

### Full pre-nomination regime (adds January guilds + BAFTA)

| Model | Mean hits@k (17 yrs) | Precision@k | NDCG@k | Brier | Log loss | Hits, 2021–25 | NDCG, 2021–25 |
|---|---|---|---|---|---|---|---|
| `precursor_count_baseline` | 7.76 | 84.4% | 0.891 | 0.0818 | 0.279 | 8.60 / 10 | 0.907 |
| `logistic_l2` ✅ | 7.88 | 85.6% | 0.903 | 0.0678 | 0.227 | 8.80 / 10 | 0.920 |
| `extra_trees` | 7.82 | 85.0% | 0.900 | 0.0729 | 0.240 | 8.80 / 10 | 0.921 |
| `lightgbm` | 7.82 | 84.8% | 0.899 | 0.0721 | 0.245 | 9.00 / 10 | 0.934 |
| `blend` | 7.76 | 84.3% | 0.896 | 0.0693 | 0.231 | 8.80 / 10 | 0.921 |

### The January jump

| Metric | Dec 29 (blend) | Full pre-nom (logistic_l2) | Change |
|---|---|---|---|
| Mean hits@k, 2009–2025 | 7.76 | 7.88 | +0.12 |
| Total hits, 2009–2025 | 132/156 | 134/156 | +2 |
| Mean hits, 2021–2025 (of 10) | 8.80 | 8.80 | +0.00 |
| Mean NDCG@k, 2009–2025 | 0.888 | 0.903 | +0.016 |
| Mean Brier, 2009–2025 | 0.0834 | 0.0678 | -0.0156 |

An honest read: in this dataset the January guilds add **+2 correct
nominees over 17 seasons** to the hit count, and a much larger improvement in calibration (Brier
0.0834 → 0.0678). December precursors already pick out most of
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

| Regime | Group dropped | Mean hits | Δ hits | Δ NDCG | Δ Brier ×1000 |
|---|---|---|---|---|---|
| as_of_dec29 | Critics Choice | 7.59 | -0.18 | -0.018 | +17.70 |
| as_of_dec29 | Golden Globes | 7.41 | -0.35 | -0.045 | +13.90 |
| as_of_dec29 | AFI Top 10 | 7.76 | +0.00 | +0.001 | -0.10 |
| as_of_dec29 | NBR | 7.71 | -0.06 | -0.003 | -2.30 |
| as_of_dec29 | Festivals (Cannes+Venice+TIFF) | 7.65 | -0.12 | -0.007 | +0.60 |
| as_of_dec29 | Critics Circles+Gotham | 7.65 | -0.12 | -0.010 | +4.30 |
| full_pre_nomination | PGA | 7.82 | +0.06 | +0.001 | +7.40 |
| full_pre_nomination | DGA | 7.82 | +0.06 | +0.003 | +0.90 |
| full_pre_nomination | SAG | 7.82 | +0.06 | +0.004 | -0.20 |
| full_pre_nomination | WGA | 7.82 | +0.06 | +0.004 | -0.10 |
| full_pre_nomination | BAFTA | 7.82 | +0.06 | +0.003 | +2.30 |
| full_pre_nomination | all Group B (Group A only) | 7.76 | +0.00 | -0.009 | +14.10 |
| comparison | Full pre-nomination (reference) | 7.76 | +0.00 | +0.000 | +0.00 |

![Precursor ablations](outputs/charts/precursor_ablations.png)

Takeaways:

- **In December, Golden Globes is the group the model can least afford to lose** when measured by hits. By
  calibration, removing **Critics Choice** hurts the most.
  Removing AFI Top 10 costs no hits, which suggests those signals are mostly redundant with the rest of the December slate.
- **In the full season,** dropping any single January group (PGA, DGA, SAG, WGA or BAFTA) costs **no** top-k hits; each removal is flat or slightly positive. By calibration, **PGA** is the January group the model
  leans on most. Dropping all of Group B changes mean hits by +0.00 and Brier by
  +14.1×10⁻³ for `blend`. The guilds overlap heavily (PGA, DGA and SAG
  usually agree with each other and with December's Globes and Critics Choice), so for this model most of
  their value shows up as **sharper probabilities rather than different top-k picks**. The bigger hit gain
  in the January jump table comes from switching to the best full-regime model (`logistic_l2`).
- These deltas come from 17 seasons. A change of ±0.06 hits is one film in one year, so read them as
  directional.

## Blind spots: where the December model misses

These are the actual nominees the Dec-29 model ranked outside the top *k* in its out-of-fold backtest,
sorted from biggest surprise down:

| Film year | Actual nominee | Dec-29 model rank | k | P(nom) | Dec-29 precursors |
|---|---|---|---|---|---|
| 2009 | The Blind Side | 24 | 10 | 4% | none |
| 2009 | District 9 | 23 | 10 | 4% | none |
| 2017 | Phantom Thread | 21 | 9 | 4% | NBR |
| 2025 | F1 | 19 | 10 | 4% | NBR |
| 2016 | Hidden Figures | 21 | 9 | 4% | NBR |
| 2024 | I'm Still Here | 22 | 10 | 5% | none |
| 2022 | All Quiet on the Western Front | 18 | 10 | 5% | none |
| 2014 | American Sniper | 15 | 8 | 10% | AFI, NBR |
| 2020 | Judas and the Black Messiah | 14 | 8 | 12% | AFI, NBR |
| 2022 | Triangle of Sadness | 12 | 10 | 12% | GG, Palme |
| 2010 | The Kids Are All Right | 11 | 10 | 13% | GG, AFI, Gotham |
| 2021 | Drive My Car | 11 | 10 | 23% | NYFCC, LAFCA |
| 2012 | Amour | 11 | 9 | 31% | LAFCA, Palme |
| 2011 | Extremely Loud & Incredibly Close | 11 | 9 | 31% | CCA |

14 of the 24 misses had **one or zero** December precursors. The model can't see these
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
**0.1 correct nominees** compared with this
December forecast.

*Caveats: 17 seasons is a small sample; the contender pool only includes films with at least one tracked
precursor, so a film with zero tracked honors can never be predicted; and Academy membership has changed
a lot since 2016, so older years may weigh less on current voting than the model assumes.*
