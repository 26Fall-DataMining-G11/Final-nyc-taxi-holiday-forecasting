# Permutation importance and TreeSHAP (development folds 2022–2024)

Source: `src/08_importance.py` (runtime 572 s), figure `src/09_fig_importance.py` →
`reports/fig_importance.png`. Tables: `data/results/importance.csv`, `shap_groups.csv`,
`shap_zones.csv`. The plan's headline numbers come from the 2025 test, run once after the
freeze with the same script. These development numbers are for choosing the write-up, not for
the conclusion.

Method
- Model C, refit per fold with the fixed settings (63 leaves, min 200, 1000 trees).
- A feature (or group) is shuffled across all of the test year's Nov–Dec model rows, and MAE is
  measured on Dec 24–25. Shuffling over the whole year, not inside the holiday, is deliberate:
  inside Dec 24–25 the holiday flags take one or two values, so a within-holiday shuffle would
  test almost nothing.
- 5 shuffles per feature (seeds 42–46). 95% CI: 6-hour circular block bootstrap on the hourly
  paired error difference, 4 blocks per day, 1,000 resamples (same scheme as the main test).
- Base MAE per fold reproduces E3 (2022: 8.499).

## Groups (shuffled together)

| Group | 2022 | 2023 | 2024 | Mean | CI excludes 0 |
|---|---:|---:|---:|---:|---:|
| Daily/weekly cycle (lag24, lag168, week4_mean) | 28.9 | 32.8 | 36.8 | 32.8 | 3/3 |
| Recent volume (lag2, roll6, recent_vs_lastweek) | 4.37 | 4.75 | 5.75 | 4.96 | 3/3 |
| Base calendar (zone, month, day, dow, hour) | 4.42 | 3.91 | 6.15 | 4.82 | 3/3 |
| Holiday calendar F (9 features) | 1.95 | 3.54 | 3.33 | 2.94 | 3/3 |
| HSI S (hsi, hsi_years) | 0.24 | 0.25 | 0.96 | 0.48 | 1/3 |

Units: MAE increase in trips / zone / hour (base Christmas MAE ≈ 7).

## Single features (3-fold mean, Christmas)

| Feature | Mean | CI excludes 0 | Note |
|---|---:|---:|---|
| week4_mean | 19.06 | 3/3 | takes the credit for the whole weekly-cycle group |
| lag24 | 5.17 | 3/3 | |
| day (day of month) | 4.42 | 3/3 | acts as a Dec 24 / 25 marker |
| lag2 | 3.60 | 3/3 | |
| recent_vs_lastweek | 1.70 | 3/3 | |
| hol_block | 1.65 | 3/3 | the one F feature that matters on its own |
| hour | 1.47 | 3/3 | |
| days_to_holiday | 0.58 | 3/3 | |
| hsi | 0.46 | 1/3 | only 2024 |
| lag168 | 0.06 | 1/3 | redundant with week4_mean (ρ 0.991) |
| is_xmas, is_xmas_eve | 0.09, −0.02 | 2/3, 1/3 | redundant with day + hol_block |

Findings
1. **Redundancy hides importance one feature at a time.** lag168 alone ≈ 0 while week4_mean is
   19; is_xmas alone ≈ 0.1 while the F group is 2.9. This is why the group table is the main
   result. Plan §7 anticipated exactly this.
2. **The holiday calendar F is clearly used** (CI excludes 0 every year, 2.0–3.5 trips). Most of
   it goes through `hol_block`, which tells the model which 6-hour block of which holiday it is.
   `day` (day of month) also carries holiday information, which explains why set A (with `day`)
   already did well on Christmas in E3.
3. **HSI is used little once F is present** (0.24, 0.25, 0.96; CI excludes 0 only in 2024).
   Consistent with E3 (H3 not supported) and with HSI having more history years by 2024.
4. **Thanksgiving leans more on F** (group 4.70 vs 2.94), as H4 predicts; on other December days
   F matters little (0.53).

## TreeSHAP direction (signed contribution, trips / zone / hour, 3-fold mean)

| Group | Dec 24–25 | Paired days (−7, −14) | Holiday − paired |
|---|---:|---:|---:|
| Base calendar | −7.7 | +5.3 | −13.0 |
| Recent volume | −18.2 | −4.7 | −13.5 |
| Daily/weekly cycle | −57.4 | −63.8 | +6.4 |
| Holiday calendar F | −5.8 | +0.7 | −6.6 |
| HSI S | −4.1 | +0.2 | −4.2 |
| Prediction (raw) | 33.6 | 64.5 | −30.9 |

Mean actual: 32.8 on the holiday vs 65.4 on the paired days.

- Direction matches the hypotheses: F and HSI push holiday predictions down and are close to
  zero on ordinary days. The weekly-cycle group does not push down on the holiday (it is what
  the last week looked like), which is the H1 bias the other groups correct.
- The downward correction is split across `day`/calendar (−13), the recent level (−13.5),
  F (−6.6) and HSI (−4.2). HSI has a visible SHAP share but small permutation importance: when
  HSI is shuffled, F and `day` still mark the holiday, so the error barely rises. Both are
  model attributions, not causal effects of the holiday.
- Representative zones (2024, `shap_zones.csv`): on Dec 25 12–18h, F and HSI together lower the
  prediction by about 41 trips in Midtown Center (161), 22 in Times Sq (230) and 50 in Upper East
  Side North (236); the model is within 15 trips of the actual count in all three.

## For the report

Use the group table and the figure in §7.3. Say that single-feature importance understates
correlated features and give week4_mean vs lag168 as the example. State that F is reliably used
and HSI is not, matching E3, and that the 2025 numbers replace these after the test.
