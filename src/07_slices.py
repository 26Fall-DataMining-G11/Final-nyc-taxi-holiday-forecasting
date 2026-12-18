"""E4 slices of the E3 ablation predictions (plan section 7).

Usage: python3 src/07_slices.py

Reads data/results/ablation_predictions.parquet (no refitting) and splits the error by:
  day         first vs second holiday day (Dec 24 / Dec 25; Thanksgiving Thu / Fri);
              not used for dec_other (31 single days are too noisy; see the near-holiday rows)
  near        dec_other only: Dec 22-23 and Dec 26-27 (two days either side) vs the rest
  block       hour of day in 6-hour blocks (0-6, 6-12, 12-18, 18-24)
  volume      zone volume tertile; per fold, from the mean daily pickups of each zone over that
              fold's training years only (Oct-Dec, all days), so the test year is never used
  crz         inside / outside the congestion relief zone (Manhattan at or below 60th St),
              from data/crz_zones.csv; islands (103-105, 202) are left out of this slice
Periods: christmas (main), thanksgiving, dec_other. Methods: R (baseline), R+F, C.

Outputs in data/results/: slices_metrics.csv (per year), slices_summary.csv (3-fold mean,
with C vs R difference and the number of years where C beats R), slices_tertiles.csv.
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from metrics import periods  # noqa: E402

RES = os.path.join(ROOT, "data", "results")
METHODS = ["R", "R+F", "C"]
PERIODS = ["christmas", "thanksgiving", "dec_other"]
TIERS = ["low", "mid", "high"]


def volume_tiers(grid, test_year):
    """Zone tertiles from training years (< test_year) mean daily pickups."""
    g = grid[(grid.year < test_year) & ~grid.dst_dup & ~grid.suspect_outage]
    daily = g.groupby(["zone", g.ts.dt.date]).y.sum().groupby("zone").mean()
    tier = pd.qcut(daily.rank(method="first"), 3, labels=TIERS)
    return pd.DataFrame({"zone": daily.index, "daily_mean": daily.values, "tier": tier.astype(str).values,
                         "year": test_year})


def slice_metrics(pred, grid, crz):
    """pred: year, zone, ts, y and columns R, R+F, C. Returns (per-year slice table, tiers)."""
    tiers = pd.concat([volume_tiers(grid, y) for y in sorted(pred.year.unique())])
    pred = pred.merge(tiers[["year", "zone", "tier"]], on=["year", "zone"], how="left")
    pred = pred.merge(crz[["zone", "crz"]], on="zone", how="left")
    pred["block"] = (pred.ts.dt.hour // 6 * 6).map(lambda h: f"{h:02d}-{h + 6:02d}")
    assert pred.tier.notna().all() and pred.crz.notna().all()

    rows = []
    for year, py in pred.groupby("year"):
        date = py.ts.dt.date
        for pname in PERIODS:
            days = periods(year)[pname]
            s = py[date.isin(days)].copy()
            if pname == "dec_other":
                near = {d for d in days if d.day in (22, 23, 26, 27)}
                s["near"] = np.where(s.ts.dt.date.isin(near), "near (22-23, 26-27)", "rest")
                dims = ["all", "near", "block", "volume", "crz"]
            else:
                s["day"] = np.where(s.ts.dt.date == days[0], "day1", "day2")
                dims = ["all", "day", "block", "volume", "crz"]
            for dim in dims:
                if dim == "all":
                    groups = [("all", s)]
                else:
                    col = {"volume": "tier"}.get(dim, dim)
                    src = s[s.crz != "excluded"] if dim == "crz" else s
                    groups = list(src.groupby(col))
                for level, g in groups:
                    r = {"year": year, "period": pname, "slice": dim, "level": level, "n": len(g),
                         "y_mean": g.y.mean()}
                    for m in METHODS:
                        e = g[m] - g.y
                        r[f"MAE_{m}"] = e.abs().mean()
                        r[f"bias_{m}"] = e.mean()
                    rows.append(r)
    per_year = pd.DataFrame(rows)
    per_year["d_C_R"] = per_year.MAE_C - per_year.MAE_R
    per_year["pct_C_R"] = 100 * per_year.d_C_R / per_year.MAE_R
    per_year["d_F_R"] = per_year["MAE_R+F"] - per_year.MAE_R
    return per_year, tiers


def main():
    pred = pd.read_parquet(os.path.join(RES, "ablation_predictions.parquet"))
    grid = pd.read_parquet(os.path.join(ROOT, "data", "processed", "grid_dev.parquet"))
    crz = pd.read_csv(os.path.join(ROOT, "data", "crz_zones.csv"))
    per_year, tiers = slice_metrics(pred, grid, crz)

    key = ["period", "slice", "level"]
    summ = per_year.groupby(key, sort=False).agg(
        n=("n", "sum"), y_mean=("y_mean", "mean"),
        MAE_R=("MAE_R", "mean"), MAE_RF=("MAE_R+F", "mean"), MAE_C=("MAE_C", "mean"),
        d_C_R=("d_C_R", "mean"), d_C_R_min=("d_C_R", "min"), d_C_R_max=("d_C_R", "max"),
        pct_C_R=("pct_C_R", "mean"), years_C_better=("d_C_R", lambda d: int((d < 0).sum())),
        bias_R=("bias_R", "mean"), bias_C=("bias_C", "mean")).reset_index()

    per_year.round(4).to_csv(os.path.join(RES, "slices_metrics.csv"), index=False)
    summ.round(3).to_csv(os.path.join(RES, "slices_summary.csv"), index=False)
    tiers.round(2).to_csv(os.path.join(RES, "slices_tertiles.csv"), index=False)

    pd.set_option("display.width", 200)
    cols = ["n", "y_mean", "MAE_R", "MAE_RF", "MAE_C", "d_C_R", "d_C_R_min", "d_C_R_max", "pct_C_R",
            "years_C_better", "bias_R", "bias_C"]
    for pname in PERIODS:
        print(f"\n== {pname} (3-fold mean) ==")
        print(summ[summ.period == pname].set_index(["slice", "level"])[cols].round(2).to_string())
    # tier stability across folds
    t = tiers.pivot(index="zone", columns="year", values="tier")
    print("\nzones whose tier changes across folds:", int((t.nunique(axis=1) > 1).sum()))


if __name__ == "__main__":
    main()
