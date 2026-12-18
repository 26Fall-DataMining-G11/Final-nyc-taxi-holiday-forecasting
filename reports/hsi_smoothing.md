# HSI smoothing robustness (development folds 2022–2024)

Source: `src/10_hsi_smoothing.py` (runtime 819 s), table `data/results/hsi_smoothing_metrics.csv`.
HSI = (H − N) / (N + s). The design value s = 20 was fixed in the plan before this check; models
C and C−F (= R + S) were refit with s ∈ {5, 20, 50}, all other settings fixed. s = 20 reproduces
E3 exactly.

## 3-fold mean MAE (trips / zone / hour)

| Model | Period | s = 5 | s = 20 | s = 50 | Range |
|---|---|---:|---:|---:|---:|
| C | Christmas | 6.95 | 6.99 | 7.07 | 0.12 |
| C | Thanksgiving | 7.92 | 8.01 | 7.99 | 0.09 |
| C | Other December | 8.65 | 8.61 | 8.64 | 0.04 |
| C−F | Christmas | 7.01 | 6.99 | 6.95 | 0.06 |
| C−F | Thanksgiving | 8.57 | 8.59 | 8.49 | 0.10 |
| C−F | Other December | 8.62 | 8.63 | 8.57 | 0.06 |

## C vs baseline R, per year (%, negative = C better)

| Period | s | 2022 | 2023 | 2024 |
|---|---:|---:|---:|---:|
| Christmas | 5 | −5.8 | −9.0 | −13.1 |
| Christmas | 20 | −3.2 | −9.7 | −13.8 |
| Christmas | 50 | −2.0 | −8.9 | −13.0 |
| Other December | 5 | +1.8 | +1.1 | −0.7 |
| Other December | 20 | +1.6 | +0.8 | −1.5 |
| Other December | 50 | +2.1 | +1.4 | −1.6 |
| Thanksgiving | 5 | −28.8 | −17.6 | −26.9 |
| Thanksgiving | 20 | −26.8 | −16.2 | −27.5 |
| Thanksgiving | 50 | −27.3 | −16.0 | −27.7 |

## Reading

- **Robust.** The smoothing value moves the 3-fold Christmas MAE by at most 0.12 trips, about
  one fifth of the C − R gain (0.66) and below the 5% threshold in trips (≈ 0.38). Thanksgiving
  and other December move by ≤ 0.10. The H2–H4 conclusions do not change with s.
- **HSI itself barely changes.** Mean HSI on holiday rows is −0.26 for all three values; only the
  upper tail shrinks with larger s (95th percentile 0.51 → 0.42 → 0.37), i.e. smoothing mainly
  damps the ratio in quiet zones, as intended.
- **2022 is the sensitive year.** With s = 5 the 2022 Christmas gain is −5.8%, with s = 50 it is
  −2.0%; s = 50 also pushes 2022 other-December to +2.1% (just over the 2% limit). The other two
  years hardly move. This is the same weak year as in E3, E4 and E6 (abnormal reference week in
  Times Sq).
- **The design value stays s = 20.** Switching to s = 5 after seeing these numbers would be
  tuning on the development test years; the difference is within the year-to-year spread.
  The report states the check and its range.
