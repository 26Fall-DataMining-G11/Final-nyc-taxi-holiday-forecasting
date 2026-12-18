# E4 slices (development folds 2022–2024)

Source: `src/07_slices.py`, run on `data/results/ablation_predictions.parquet` (no refitting).
Full tables: `data/results/slices_summary.csv` (3-fold mean) and `slices_metrics.csv` (per year).
MAE in trips / zone / hour. Δ = MAE(C) − MAE(R); negative means C is better.
"Years" = number of the three test years in which C beats R.

Slice definitions
- Day: first vs second holiday day (Dec 24 / Dec 25; Thanksgiving Thu / Fri).
- Block: hour of day in 6-hour blocks.
- Volume: zone tertiles of mean daily pickups, computed per fold from that fold's training years
  only (Oct–Dec). 23 zones per tier; 2 zones change tier across folds. Cut points for the 2024
  fold: low < 731, mid 731–3,569, high ≥ 3,681 trips / day.
- CRZ: congestion relief zone (Manhattan at or below 60th St), 38 zones in, 27 out; the four
  island zones (103–105, 202) are left out. List and boundary notes: `data/crz_zones.csv`.

## Christmas (Dec 24–25)

| Slice | Level | n | MAE R | MAE R+F | MAE C | Δ C−R | Δ % | Years |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| All | all | 9,936 | 7.65 | 7.05 | 6.99 | −0.66 | −8.9 | 3 |
| Day | Dec 24 | 4,968 | 7.89 | 7.99 | 7.93 | +0.05 | +0.1 | 2 |
| Day | Dec 25 | 4,968 | 7.41 | 6.10 | 6.05 | −1.36 | −18.5 | 3 |
| Block | 00–06 | 2,484 | 4.47 | 4.16 | 4.09 | −0.38 | −7.6 | 3 |
| Block | 06–12 | 2,484 | 5.65 | 4.77 | 4.91 | −0.74 | −13.1 | 3 |
| Block | 12–18 | 2,484 | 10.91 | 9.83 | 9.61 | −1.31 | −12.0 | 3 |
| Block | 18–24 | 2,484 | 9.56 | 9.42 | 9.36 | −0.20 | −2.8 | 2 |
| Volume | high | 3,312 | 14.96 | 13.31 | 13.09 | −1.88 | −12.7 | 3 |
| Volume | mid | 3,312 | 6.45 | 6.10 | 6.10 | −0.35 | −5.8 | 3 |
| Volume | low | 3,312 | 1.53 | 1.72 | 1.78 | +0.25 | +14.6 | 1 |
| CRZ | in | 5,472 | 9.05 | 8.36 | 8.29 | −0.76 | −8.6 | 3 |
| CRZ | out | 3,888 | 6.80 | 6.23 | 6.19 | −0.62 | −9.4 | 2 |

Findings
1. **The gain is almost all on Dec 25.** Dec 25: −18.5%, every year (−15.6, −18.9, −21.2%).
   Dec 24: no net gain (+8.2, −1.0, −7.0%). This matches the EDA result that the Dec 24 zone
   pattern repeats poorly across years (ρ 0.39–0.47 when a Sunday Dec 24 is involved), while
   Dec 25 repeats strongly (ρ 0.95–0.97).
2. **The gain is in high-volume zones.** High tier −12.7% (−1.88 trips) in all three years. The
   low tier gets worse by +0.25 trips (+14.6%), driven by 2022 (+0.84, +48%). In absolute terms
   this is small, but the holiday features over-predict quiet zones in the first post-pandemic year.
3. **Evening (18–24) gains least and is not consistent** (2022 +12.1%, 2023 −5.6%, 2024 −15.0%).
   The same 2022 Christmas Eve evening (a Saturday) drives both the Dec 24 and the 18–24 result.
4. **No CRZ difference in the development years:** in −8.6% (3/3), out −9.4% (2/3). The CRZ
   only starts on 2025-01-05, so this is the pre-policy reference. If the 2025 test shows the
   gain inside the zone clearly below the outside, it is reported as a limitation (plan §8),
   not fixed after the test.

## Thanksgiving (Thu–Fri)

| Slice | Level | MAE R | MAE C | Δ % | Years |
|---|---|---:|---:|---:|---:|
| All | all | 10.55 | 8.01 | −23.5 | 3 |
| Day | Thu | 11.67 | 8.07 | −30.0 | 3 |
| Day | Fri | 9.43 | 7.96 | −15.4 | 3 |
| Volume | high / mid / low | 21.14 / 8.88 / 1.63 | 16.17 / 6.42 / 1.45 | −22.8 / −27.3 / −10.7 | 3 / 3 / 3 |
| CRZ | in / out | 12.63 / 9.18 | 9.59 / 6.97 | −23.3 / −23.8 | 3 / 3 |

Every Thanksgiving slice improves in every year (all 3/3). The gain is spread across days,
blocks and zone tiers, unlike Christmas.

## Other December days (cost side of the threshold)

No slice moves by more than ±0.9% on average (blocks, tiers, CRZ). The two days on each side of
Christmas (Dec 22–23, 26–27) are the only group with a consistent small cost: +0.10 trips
(+1.3%), worst on Dec 22 (+3.5%) and Dec 26 (+2.7%). The holiday-distance features seem to
leak a little of the holiday effect into the neighbouring days. Still within the 2% limit as a
group; to be checked in the error analysis.

## What this means for the app user

The model's improvement is concentrated in the places and times a driver-guidance app cares
about most: busy zones (high tier, −1.9 trips / zone / hour) on Christmas Day afternoon. Christmas
Eve, the evening, and quiet zones are not helped, and the Top-14 ranking does not change (E3).
The recommendation is therefore to use the model for estimating how much supply each busy zone
needs on Dec 25, not for re-ranking zones, and not to rely on it for Dec 24 evening.
