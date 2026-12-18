# E6 error analysis (model C, development folds 2022–2024)

Source: `src/11_error_analysis.py` on the fixed E3 predictions (no refitting). Tables in
`reports/err_*.csv`, printout `reports/error_analysis.log`, figure `reports/fig_err_hours.png`.
e = prediction − actual (positive = over-prediction); Christmas = Dec 24–25; 9,936 zone-hours.

## 1. Where the error is

- **Concentrated in a few cells.** The largest 10% of zone-hours hold 45% of all absolute error;
  the 10 worst zones hold 35%. All 10 are busy Midtown / Upper East / Upper West Side zones.
- **Stable across years.** The ranking of zones by MAE is almost the same every year
  (Spearman ρ 0.95–0.97). Most of the error is scale: busy zones have large counts and large
  absolute errors. In relative terms (WAPE) the worst zones are the quiet northern and island
  zones (Roosevelt Island, Randalls Island, Inwood), where a handful of trips is 100% error.
- **C helps the big cells, not the typical cell.** C beats R in only 49% of zone-hours, but on
  the busiest 10% of cells it lowers MAE by 1.50 trips (other cells: −0.56). This is the same
  picture as E4 (gain in the high-volume tier).

## 2. When: Dec 24 afternoon and evening

Figure `fig_err_hours.png`: on Dec 25 C is below R in 23 of 24 hours, with the largest gap at
13–17h. On Dec 24 the two curves overlap, and C is worse in 13 of 24 hours, including 13–17h and
20–23h. Christmas Eve is where the model still fails.

## 3. Recurring large errors (`err_top_cells.csv`)

Holiday ÷ paired-day (−7, −14) pickups in the same hours, per year (`err_cases.csv`):

| Case | 2017 | 2018 | 2019 | 2022 | 2023 | 2024 |
|---|---:|---:|---:|---:|---:|---:|
| All Manhattan, Dec 24 18–24h | 0.83 | 0.57 | 0.53 | 0.50 | 0.80 | 0.45 |
| All Manhattan, Dec 25 12–18h | 0.56 | 0.50 | 0.45 | 0.53 | 0.47 | 0.48 |
| Times Sq, Dec 24 18–24h | 0.92 | 0.58 | 0.55 | **2.44** | 0.65 | 0.53 |
| Midtown Center, Dec 24 18–24h | 0.95 | 0.49 | 0.50 | **1.40** | 0.76 | 0.42 |
| Penn Station, Dec 25 12–18h | 0.80 | 0.78 | 0.53 | 0.97 | 0.74 | 0.70 |
| Dec 24 weekday | Sun | Mon | Tue | Sat | Sun | Tue |

Three patterns:

1. **Christmas Eve depends on the weekday; Christmas Day does not.** Dec 25 afternoon is
   0.45–0.56 of a normal day every year. Dec 24 evening is about 0.8 when it falls on a Sunday
   (2017, 2023) and about 0.5 otherwise. With only six years, each weekday is seen once or twice,
   so the model cannot learn this well. This is the main reason the Dec 24 gain is small and
   inconsistent (E4).
2. **An abnormal reference week breaks the lag features (Times Sq, 2022).** Times Sq Saturday
   evening pickups in Oct–Nov 2022 were about 1,000 (18–24h total), but Dec 10 and Dec 17 were
   511 and 519, then Dec 24 was 1,259. The cause is not in our data (possibly street closures or
   an event). The model trusts last week's level and under-predicts Dec 24 evening by about 80
   trips / hour (18–24h mean); four of the 15 largest errors are Times Sq on Dec 24 2022, 17–20h. The 2.44 ratio
   is an artefact of the low reference week, not a holiday surge. This is also why 2022 is the
   weakest fold in E3.
3. **Transport hubs on Christmas Day (Penn Station).** Penn Station is under-predicted on Dec 25
   afternoon in every development year (12–18h mean −20 to −28 trips / hour): people arriving
   by train still take taxis, so the zone drops less than the rest of Manhattan (ratio 0.70–0.97 vs
   about 0.5). The zone-specific HSI should capture this, but its history includes 2019 (0.53),
   which pulls it down. The opposite case is Dec 24 evening 2024, a Tuesday: Midtown Center and
   Lincoln Square East are over-predicted by +89 to +114 trips in single hours (ratio 0.42 and
   0.41, the lowest of all years).

## 4. Cost on the neighbouring days (`err_near_days.csv`)

C − R MAE on Dec 20–28 (excluding 24–25): mean +0.07 to +0.30, worst on Dec 22 (+0.30) and
Dec 21 / 26 (+0.21). Almost all of it is 2022 (+0.39 to +0.96); in 2023 it is ≤ +0.20 and in
2024 C is better or equal on every day. So the "holiday leaking into neighbouring days" seen in
E4 is mainly one year, not a systematic effect of `days_to_holiday`. The whole of other December
stays within the 2% limit in every year (E3).

## 5. Limitations and next steps (for the report)

- Dec 24 needs weekday-specific holiday information. Six years cannot separate a Sunday Eve from
  a Tuesday Eve; this is a data limit, not a tuning problem. Next step: an interaction between
  holiday and weekday, or more years of data (TLC data go back to 2009; trips before mid-2016
  have coordinates instead of zone IDs and would need mapping to zones).
- An unusual reference week (closures, events, weather) propagates through lag168 / week4_mean.
  An event calendar or street-closure data would be the next feature source.
- Transport hubs such as Penn Station behave differently on Christmas Day;
  a zone-type feature (hub / office / residential / tourist) could help.
- Errors are dominated by busy zones; MAE improvements mainly reflect those. For the
  driver-guidance user this is the relevant part, but it should be stated.
