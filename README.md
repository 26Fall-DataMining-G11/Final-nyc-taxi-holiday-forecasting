# Who Still Takes a Taxi on Christmas?

**Holiday features and neighborhoods in Manhattan taxi demand forecasting**

Hourly Yellow Taxi pickup forecasting for the 69 Manhattan zones, NYCU Data Mining final project (Team G11).

Question: once a model already sees the most recent completed hour, how much do holiday calendar features and each zone's historical holiday response (HSI) still improve the forecast on Christmas Eve / Christmas Day? Thanksgiving, whose date moves every year, is the second holiday.

## Main results (2025 test, run once)

| MAE, trips per zone-hour | Everyday model (LGBM-R) | + holiday features (Set C) | Change |
|---|---|---|---|
| Christmas (Dec 24-25) | 8.12 | 7.31 | -10.0% |
| Thanksgiving | 12.49 | 9.08 | -27.3% |
| Other December days | 9.50 | 9.70 | +2.09% (limit fixed beforehand: 2%) |

Set C misses the ordinary-day limit, so it is not adopted as an always-on model. In an exploratory analysis after the test, Chinatown keeps 118% of its normal demand on Christmas (11:00-23:00) against 45% in the median zone.

Report: `report/FinalProject_G11_report.pdf`. Slides: `slides/FinalProject_G11_presentation.pdf`.

## Data

Source: [NYC TLC Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page), Yellow Taxi monthly Parquet files, plus the [taxi zone lookup](https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv).

| Use | Years | Months |
|---|---|---|
| Development (train / validation folds) | 2017, 2018, 2019, 2022, 2023, 2024 | Oct–Dec |
| Held-out test, evaluated once after the design is frozen | 2025 | Oct–Dec |

2020–2021 are excluded. Raw files (1.81 GB, 119,365,843 rows) are not stored in this repository; `data/manifest.csv` records each file's URL, size, SHA-256, row count and column types.

## Reproduce

Requires Python 3 with `pyarrow`, `pandas`, `numpy`, `scipy`, `scikit-learn`, `lightgbm`, `matplotlib`, `pytest`.

```bash
python3 src/01_download.py        # downloads 21 monthly files to data/raw/, writes data/manifest.csv
python3 src/02_build_grid.py      # builds data/processed/grid_dev.parquet and audit tables (dev years only)
python3 src/03_check_pilot.py     # reproduces the December 2024 pilot numbers
python3 src/04_baselines.py       # rule baselines, Ridge + R, LightGBM + R (tuning per fold)
python3 src/05_eda.py             # training-only EDA (2017-2019), figures in reports/
python3 src/06_ablation.py        # E3 ablation: sets A, B, R, R+F, C, C-F
python3 src/07_slices.py          # E4 slices
python3 src/08_importance.py      # permutation importance and TreeSHAP
python3 src/09_fig_importance.py  # importance figure
python3 src/10_hsi_smoothing.py   # HSI smoothing robustness (5 / 20 / 50)
python3 src/11_error_analysis.py  # E6 error analysis
python3 src/12_final_tuning.py    # parameter selection for the final model (dev data only)
python3 src/13_final_test.py --dry-run   # rehearsal of the final run on 2024
python3 -m pytest tests           # leakage and inference tests
python3 src/14_neighborhoods.py   # after the test: restaurants and Christmas demand by zone (needs shapely)
python3 src/15_robustness.py      # after the test: tree count (development folds) and dispatch impact
python3 src/16_slide_charts.py    # charts used in the slides
```

The design is frozen in [`FREEZE.md`](FREEZE.md) (tag `design-freeze`). Only after that,
`02_build_grid.py --include-test` adds 2025 and `13_final_test.py --final` runs the one-time test.
Development write-ups are in `reports/` (`ablation_summary.md`, `slices_summary.md`,
`importance_summary.md`, `hsi_smoothing.md`, `error_analysis.md`, `eda_summary.md`).

## Outputs in this repository

| File | Content |
|---|---|
| `data/processed/grid_dev.parquet` | 914,112 rows: `year, zone, ts, y, dst_dup, suspect_outage`. One row per Manhattan zone and local wall-clock hour, Oct 1–Dec 31, empty hours filled with 0 |
| `data/processed/audit_files.csv` | Per file: raw rows and exclusions (null time, null zone, outside the file's month, unknown zone, non-Manhattan) |
| `data/processed/audit_hours.csv` | Hourly Manhattan totals vs. the same weekday-hour median; suspected outages and holiday lows |
| `data/processed/audit_zones.csv` | Per zone and year: total pickups, share of zero hours, longest zero run |
| `data/processed/audit_holidays.csv` | Completeness of Christmas Eve/Day and Thanksgiving (+ next day) for every year |

Processing notes:
- Only `tpep_pickup_datetime` and `PULocationID` are read; rows are not filtered by fare, payment or drop-off fields, and not de-duplicated.
- Timestamps are New York local wall-clock time as recorded by TLC. On the November DST-end day the 01:00 hour contains two real hours and is flagged `dst_dup`.
- No non-holiday outage was found in the development years. The 16 hours flagged by the low-volume rule are all Christmas mornings (13–19% of a normal weekday-hour) and are kept as real data.

## Repository layout

```
src/        pipeline scripts, numbered in run order
analysis/   exploratory scripts (e.g. zone-level Christmas shift, Dec 2024)
data/       manifest, logs and aggregated outputs (raw files are git-ignored)
```
