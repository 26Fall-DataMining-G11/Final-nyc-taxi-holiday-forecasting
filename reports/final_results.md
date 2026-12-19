# Final evaluation on 2025 (one-time run)

Run once on the `design-freeze` commit (544971f), 2026-12-18, with
`src/13_final_test.py --final`; nothing was changed after the results were seen. Raw output:
`data/results/final/` (`run.log`, `metrics.csv`, `cross_year.csv`, `slices.csv`,
`importance.csv`, `top3_errors.csv`, `predictions.parquet`, `run_info.json`).
Training years 2017–2019 and 2022–2024 (600,714 rows); test 2025 (100,119 rows).
MAE in trips / zone / hour.

2025 build: raw row counts equal the plan's metadata (4,428,699 / 4,181,444 / 4,305,006); all
four holiday days complete (1,656 zone-hours each). One non-holiday hour was flagged by the
outage rule (2025-12-27 02:00, 19.97% of the weekday-hour median, just under 20%); under the
frozen rules it stays in the data.

## Main table (2025)

| Method | Christmas MAE | Christmas bias | Top-14 cov. | Other Dec MAE | Thanksgiving MAE |
|---|---:|---:|---:|---:|---:|
| zone_mean | 65.33 | +61.65 | 44.4% | 52.39 | 59.26 |
| lag168 | 46.94 | +44.83 | 47.1% | 21.29 | 40.34 |
| lag2 | 15.21 | +0.55 | 46.7% | 26.76 | 17.74 |
| ridge_R | 19.22 | +7.13 | 46.9% | 14.53 | 21.59 |
| **lgbm_R (strongest baseline)** | 8.12 | +0.09 | 49.0% | **9.50** | 12.49 |
| A | 8.27 | −1.28 | 48.9% | 10.07 | 13.20 |
| B | 7.36 | −0.37 | 49.1% | 10.06 | 9.39 |
| R+F | 7.45 | −0.28 | 49.2% | 9.52 | 9.14 |
| **C (proposed)** | **7.31** | −0.79 | 49.1% | 9.70 | **9.08** |
| C−F | 7.31 | −1.62 | 49.2% | 9.51 | 9.46 |

Oracle Top-14 coverage on Christmas: 51.2%.

## Decision (pre-specified threshold)

| Criterion | Required | 2025 | Met |
|---|---|---:|:---:|
| Christmas MAE of C vs lgbm_R | ≥ 5% lower | 9.95% lower | yes |
| Other-December MAE of C vs lgbm_R | ≤ 2% higher | 2.09% higher | **no** |

**Decision: do not adopt C as an always-on model.** The holiday gain is clear, but the cost on
ordinary December days is just over the 2% limit (+0.20 trips / zone / hour against a limit of
+0.19). With a 2% or 10% gain threshold the decision is the same (the cost criterion fails
either way; the gain is also below 10%). Top-14 coverage changes by +0.16 percentage points.

Per the plan, when only the holiday criterion is met, the recommendation is to validate a
holiday-switching strategy (C on holiday days, lgbm_R otherwise) separately, not to change the
model on the test set.

## Statistical reliability (Christmas, lgbm_R − C)

Observed paired difference +0.81 trips / zone / hour. 6-hour block bootstrap (10,000 resamples):
95% CI [+0.36, +1.33], p = 0.0018. With 3- and 12-hour blocks the direction is unchanged
(CI [+0.36, +1.29] and [+0.43, +1.19]). With 4 blocks per day the CI is indicative only.

## Cross-year consistency (main evidence; % MAE reduction of C vs R, positive = C better)

| Year | Christmas | Thanksgiving | Other December |
|---|---:|---:|---:|
| 2022 | +3.2 | +26.8 | −1.6 |
| 2023 | +9.7 | +16.2 | −0.8 |
| 2024 | +13.8 | +27.5 | +1.5 |
| 2025 (test) | +10.0 | +27.3 | −2.1 |

- Christmas: same direction in all four years, three of four above 5% → **stable improvement**
  on the holiday by the plan's rule.
- Thanksgiving: 16–28% every year, larger than Christmas → **H4 supported** (floating-date
  holiday gains most from explicit calendar features).
- Other December: C is slightly worse in three of four years (−0.8% to −2.1%). The cost is
  small but consistent, which is what tips the 2025 decision.

## Where the 2025 gain and cost are (exploratory)

- Christmas slices: Dec 24 −6.9%, Dec 25 −13.5%; every 6-hour block improves (−7.6% to −13.2%);
  high / mid / low volume −11.6% / −5.9% / −11.2%; congestion zone in −10.2%, out −9.6%. The
  congestion charge (from 2025-01-05) shows no sign of weakening the gain inside the zone.
  Unlike 2022 and 2023, Christmas Eve (a Wednesday) also improved.
- Other-December cost is spread over the month (C worse on 25 of 29 days, +0.01 to +0.67) and
  in all blocks and tiers; it is not concentrated next to Christmas. In 2025, R+F (+0.2%) and
  C−F (+0.1%) each stay within the limit on ordinary days; only their combination C exceeds it.
  This is a post-hoc observation, not a basis for changing the chosen model.
- Importance (groups, Christmas): F 3.15 [1.89, 4.41] and HSI 1.13 [0.53, 1.68]; both CIs
  exclude 0 in 2025 (HSI did so in only one of three development years).

## Three largest C errors on Christmas 2025 (`top3_errors.csv`)

| Time | Zone | Actual | C | e | lgbm_R | lag2 | lag168 | HSI |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Dec 24 15:00 | Upper East Side North | 326 | 472.9 | +146.9 | 491.2 | 403 | 626 | −0.26 |
| Dec 24 21:00 | Lincoln Square East | 156 | 284.5 | +128.5 | 309.2 | 176 | 637 | −0.36 |
| Dec 25 14:00 | Penn Station / Madison Sq West | 239 | 118.4 | −120.6 | 137.7 | 117 | 221 | −0.27 |

The same two patterns as in the development error analysis: busy Upper East / Upper West
Side zones over-predicted on Christmas Eve, and Penn Station under-predicted on Christmas Day
afternoon (a transport hub that drops less than the rest of Manhattan). C already lowers the
first two relative to lgbm_R; a hub feature is the verifiable next step for the third.
