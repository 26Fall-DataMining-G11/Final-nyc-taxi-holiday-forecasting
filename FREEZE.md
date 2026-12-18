# Design freeze (2026-12-18)

This file fixes everything that the one-time 2025 evaluation uses. It is committed together
with the code and tagged `design-freeze`; `src/13_final_test.py --final` refuses to run on any
other commit. Nothing listed here changes after the 2025 results are seen. If the improvement
is too small, it is reported as it is; the test year is not replaced.

2025 trip content has not been read before this commit. Only the file metadata (row counts,
schema) was checked in the plan stage.

## Data and sample

- NYC TLC Yellow Taxi monthly Parquet, Oct–Dec of 2017–2019, 2022–2024 (development) and
  2025 (test). Files and SHA-256 in `data/manifest.csv`. Only `tpep_pickup_datetime` and
  `PULocationID` are read.
- 69 Manhattan zones × local wall-clock hours Oct 1 – Dec 31; empty cells are 0. Exclusions
  as in `src/02_build_grid.py`: null pickup, null zone, pickup outside the file's month, zone
  not in the lookup. The duplicated 01:00 hour on the November DST-end day is excluded
  from targets and features that touch it.
- Model rows: Nov–Dec, full lag history, not DST-dependent (`features.model_rows`).
- The 2025 grid is built with `python3 src/02_build_grid.py --include-test`; the final script
  checks that its development years equal `grid_dev.parquet` exactly.

## Task

Forecast issued at t − 1 h for pickups in [t, t + 1 h) per zone; newest usable value is lag 2.
Main period Dec 24–25 (equal weight). Second holiday: Thanksgiving and the next day (2025:
Nov 27–28). Other December days (Dec 1–31 without 24–25) measure the cost.

## Training and parameters

- Final model: trained on all development years (2017–2019, 2022–2024), tested on 2025.
- Parameters chosen as in every development fold: fit 2017–2023, validate on 2024 Nov–Dec
  (all zone-hours), 18-config LightGBM grid, 4 Ridge alphas, same tie rule
  (`src/12_final_tuning.py` → `data/results/final_params.json`).
  Result: **LightGBM 63 leaves, min 200 samples per leaf, 1,000 trees; Ridge alpha 100** — the
  same values all three development folds chose (inner validation MAE 2024: 9.34; still at the
  grid boundary, as noted in the plan).
- The chosen LightGBM setting is used for every feature set. Objective L1, learning rate 0.05,
  seed 42, deterministic. Outputs clipped at 0.
- Software: Python 3.14, LightGBM 4.7.0, scikit-learn 1.9.0 (versions are saved in the run info).

## Feature sets (`src/features.py`)

| Set | Features |
|---|---|
| A | zone, month, day, dow, hour, lag2, lag24, lag168 |
| R | A + roll6_mean, roll6_std, week4_mean, recent_vs_lastweek |
| F | is_xmas_eve, is_xmas, is_tg, is_tg_next, days_to_holiday, pre_holiday_weekend, hol_block, holiday_weekend, holiday_eve_night |
| S | hsi, hsi_years — HSI = (H − N)/(N + 20), only years before the target year |
| C | R + F + S (23 features) — the proposed model |
| R+F, C−F | ablations |
| B | 12 features ranked on the training years (|Spearman| for numeric, MI for discrete, interleaved) |

HSI smoothing stays 20 (robustness 5 / 50 checked on development data only).

## Methods compared (identical rows)

zone_mean, lag168, lag2, ridge_R, **lgbm_R (strongest baseline, fixed from the development
3-fold Christmas MAE)**, A, B, R+F, C, C−F.

## Metrics

e = prediction − actual. MAE (trips / zone / hour, main), WAPE, bias, Top-14 coverage vs the
oracle (each hour, the 14 zones with the highest prediction, ties by lower zone ID).

## Decision threshold (fixed 12/17, not changed since)

Adopt the holiday features only if, in the 2025 test,
- Christmas MAE of C is at least **5%** below lgbm_R, **and**
- other-December MAE of C is at most **2%** above lgbm_R.

Also reported in one sentence: whether the conclusion changes with a 2% or 10% gain threshold,
and the Top-14 coverage difference in percentage points.

## Inference (pre-specified)

Hourly paired difference d_t = mean over zones of |e_lgbm_R| − |e_C| on Dec 24 and 25.
6-hour circular moving-block bootstrap per day, 4 blocks per day, pooled mean; 10,000
resamples, seed 42; percentile 95% CI. Two-sided p with the series centred at 0:
p = (1 + #|mean*| ≥ |observed|) / 10,001. 3- and 12-hour blocks: one sentence on whether the
direction changes. With 4 blocks per day the CI is indicative only.

**Main evidence is cross-year consistency:** the C − R difference for 2022–2025 (three
development folds + test). "Stable improvement" is written only if all four years have the same
direction and most exceed the 5% threshold. Thanksgiving 2022–2025 in the same table (H4).
Otherwise: "insufficient evidence".

## Secondary analyses on 2025 (exploratory)

- E4 slices: holiday day, 6-hour block, volume tertile (from training years), congestion zone
  in / out (`data/crz_zones.csv`). The congestion charge starts 2025-01-05; if the gain inside
  the zone is clearly smaller than outside, it is written as a limitation, not fixed.
- Permutation importance per feature and per group (1,000 resamples) and TreeSHAP group
  contributions.
- The three largest |e| of C on Dec 24–25, with lgbm_R, lag2, lag168 and HSI, kept even if
  they are in the same zone.

## Development reference (for comparison only)

3-fold mean Christmas MAE: lgbm_R 7.65, C 6.99 (C better by 3.3%, 9.7%, 13.8%);
other December 8.59 vs 8.61; Thanksgiving 10.55 vs 8.01. See `reports/ablation_summary.md`.

## Verification before the freeze

- `python3 -m pytest tests`: 11 tests pass (time truncation, no target leakage, HSI uses only
  earlier years, DST exclusion, and the bootstrap: constant series, blocks stay within a day,
  noise gives p > 0.05, a clear effect gives p < 0.01).
- Dry run on 2024 (`data/results/final_dryrun/`, train 2017–2023): all 50 metric rows, 36 slice
  rows, 28 importance rows and the Set B selection equal the development results exactly.
- `--final` refuses to run without the `design-freeze` tag (checked before any data is read).

## Run procedure

```bash
python3 src/13_final_test.py --dry-run            # rehearsal on 2024, already done before the tag
git tag design-freeze                              # on the freeze commit
python3 src/02_build_grid.py --include-test | tee data/processed/build_with_test.log
mkdir -p data/results/final && python3 src/13_final_test.py --final | tee data/results/final/run.log
```

Results go to `data/results/final/` and are committed unchanged; the write-up follows.
