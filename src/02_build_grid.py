"""Build the Manhattan zone x hour pickup grid (Oct-Dec) and audit tables.

Usage:
  python3 src/02_build_grid.py                 # development years only
  python3 src/02_build_grid.py --include-test  # also 2025 (only after the design is frozen)

Plan section 4, steps 1-3 and 5:
- Reads only tpep_pickup_datetime and PULocationID.
- Exclusions, counted per file: null pickup time, null zone, pickup outside the file's
  month, zone ID missing from the lookup. Non-Manhattan zones are counted separately.
  No other column is used to filter, and rows are not de-duplicated.
- Hours are New York local wall-clock hours, as recorded by TLC (naive timestamps).
  On the November DST-end day the 01:00 hour holds two real hours: flagged dst_dup.
- Full grid of 69 Manhattan zones x every hour Oct 1 - Dec 31; empty cells are 0.
- Suspected outages: hours whose Manhattan total is 0 or < 20% of the median of the same
  weekday-hour in that year's Oct-Dec, excluding holidays. Flagged for manual review,
  not dropped here. The same rule on holidays gives holiday_low (real low demand, kept).

Outputs in data/processed/:
  grid_dev.parquet, audit_files.csv, audit_hours.csv, audit_zones.csv, audit_holidays.csv
  With --include-test: grid_with_test.parquet and the audits with suffix _with_test.
"""
import argparse
import datetime as dt
import os

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
OUT = os.path.join(ROOT, "data", "processed")
DEV_YEARS = [2017, 2018, 2019, 2022, 2023, 2024]
TEST_YEARS = [2025]
MONTHS = [10, 11, 12]
OUTAGE_RATIO = 0.2


def load_zones():
    z = pd.read_csv(os.path.join(RAW, "taxi_zone_lookup.csv"))
    assert z.LocationID.is_unique, "LocationID not unique in lookup"
    man = z[z.Borough == "Manhattan"].set_index("LocationID").Zone.sort_index()
    return set(z.LocationID), man


def dst_end(year):
    """First Sunday of November (US DST end since 2007)."""
    d = dt.date(year, 11, 1)
    return d + dt.timedelta(days=(6 - d.weekday()) % 7)


def thanksgiving(year):
    """Fourth Thursday of November."""
    d = dt.date(year, 11, 1)
    first_thu = d + dt.timedelta(days=(3 - d.weekday()) % 7)
    return first_thu + dt.timedelta(weeks=3)


def process_file(year, month, all_ids, man_ids):
    path = os.path.join(RAW, f"yellow_tripdata_{year}-{month:02d}.parquet")
    df = pq.read_table(path, columns=["tpep_pickup_datetime", "PULocationID"]).to_pandas()
    a = {"year": year, "month": month, "raw_rows": len(df)}
    m = df.tpep_pickup_datetime.isna()
    a["null_pickup"] = int(m.sum()); df = df[~m]
    m = df.PULocationID.isna()
    a["null_zone"] = int(m.sum()); df = df[~m]
    ts = df.tpep_pickup_datetime
    m = (ts.dt.year != year) | (ts.dt.month != month)
    a["outside_month"] = int(m.sum()); df = df[~m]
    z = df.PULocationID.astype("int64")
    m = ~z.isin(all_ids)
    a["unmatched_zone"] = int(m.sum()); df = df[~m]; z = z[~m]
    m = z.isin(man_ids)
    a["non_manhattan"] = int((~m).sum())
    a["manhattan_kept"] = int(m.sum())
    df = df[m]
    cnt = (
        pd.DataFrame({"zone": df.PULocationID.astype("int64"), "ts": df.tpep_pickup_datetime.dt.floor("h")})
        .groupby(["zone", "ts"]).size().rename("y")
    )
    assert cnt.sum() == a["manhattan_kept"]
    return a, cnt


def build_year(year, counts, man):
    hours = pd.date_range(f"{year}-10-01 00:00", f"{year}-12-31 23:00", freq="h")
    idx = pd.MultiIndex.from_product([man.index, hours], names=["zone", "ts"])
    g = counts.reindex(idx, fill_value=0).reset_index()
    g["year"] = year
    g["dst_dup"] = (g.ts.dt.date == dst_end(year)) & (g.ts.dt.hour == 1)
    return g


def holiday_dates(year):
    tg = thanksgiving(year)
    return {dt.date(year, 12, 24), dt.date(year, 12, 25), tg, tg + dt.timedelta(days=1)}


def audit_hours(g):
    tot = g.groupby("ts").y.sum().rename("manhattan_total").reset_index()
    tot["year"] = tot.ts.dt.year
    tot["dow"] = tot.ts.dt.dayofweek
    tot["hour"] = tot.ts.dt.hour
    med = tot.groupby(["year", "dow", "hour"]).manhattan_total.transform("median")
    tot["ratio_to_median"] = tot.manhattan_total / med
    low = (tot.ratio_to_median < OUTAGE_RATIO) | (tot.manhattan_total == 0)
    # Holiday lows are the phenomenon under study, not outages: report them separately.
    hol = tot.ts.dt.date.isin(set().union(*(holiday_dates(y) for y in tot.year.unique())))
    tot["holiday_low"] = low & hol
    tot["suspect_outage"] = low & ~hol
    return tot


def longest_zero_run(y):
    best = cur = 0
    for v in y:
        cur = cur + 1 if v == 0 else 0
        best = max(best, cur)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--include-test", action="store_true")
    args = ap.parse_args()
    years = DEV_YEARS + (TEST_YEARS if args.include_test else [])
    os.makedirs(OUT, exist_ok=True)

    all_ids, man = load_zones()
    print(f"lookup: {len(all_ids)} unique LocationID, {len(man)} Manhattan zones")

    audits, grids = [], []
    for y in years:
        parts = []
        for m in MONTHS:
            a, cnt = process_file(y, m, all_ids, set(man.index))
            audits.append(a); parts.append(cnt)
            print(f"{y}-{m:02d} raw {a['raw_rows']:>10,d}  kept(Manhattan) {a['manhattan_kept']:>10,d}", flush=True)
        g = build_year(y, pd.concat(parts), man)
        assert g.y.sum() == sum(x["manhattan_kept"] for x in audits if x["year"] == y)
        grids.append(g)

    grid = pd.concat(grids, ignore_index=True)
    hours = audit_hours(grid)
    grid = grid.merge(hours[["ts", "suspect_outage"]], on="ts", how="left")

    # zone audit: per year
    zrows = []
    for (yr, z), s in grid.sort_values("ts").groupby(["year", "zone"]):
        zrows.append({"year": yr, "zone": z, "zone_name": man[z], "total": int(s.y.sum()),
                      "zero_share": round(float((s.y == 0).mean()), 4),
                      "longest_zero_run_h": longest_zero_run(s.y.values)})
    zones = pd.DataFrame(zrows)

    # holiday completeness
    hrows = []
    for yr in years:
        tg = thanksgiving(yr)
        for name, d in [("christmas_eve", dt.date(yr, 12, 24)), ("christmas", dt.date(yr, 12, 25)),
                        ("thanksgiving", tg), ("thanksgiving_next", tg + dt.timedelta(days=1))]:
            s = grid[grid.ts.dt.date == d]
            hrows.append({"year": yr, "holiday": name, "date": d.isoformat(), "zone_hours": len(s),
                          "trips": int(s.y.sum()), "zero_cells": int((s.y == 0).sum()),
                          "suspect_outage_hours": int(s.loc[s.suspect_outage, "ts"].nunique()),
                          "dst_dup_cells": int(s.dst_dup.sum())})
    hol = pd.DataFrame(hrows)

    name = "grid_with_test.parquet" if args.include_test else "grid_dev.parquet"
    grid[["year", "zone", "ts", "y", "dst_dup", "suspect_outage"]].to_parquet(os.path.join(OUT, name), index=False)
    sfx = "_with_test" if args.include_test else ""  # keep the development audits unchanged
    pd.DataFrame(audits).to_csv(os.path.join(OUT, f"audit_files{sfx}.csv"), index=False)
    hours.to_csv(os.path.join(OUT, f"audit_hours{sfx}.csv"), index=False)
    zones.to_csv(os.path.join(OUT, f"audit_zones{sfx}.csv"), index=False)
    hol.to_csv(os.path.join(OUT, f"audit_holidays{sfx}.csv"), index=False)

    # summary
    af = pd.DataFrame(audits)
    print("\nexclusions by year:")
    print(af.groupby("year")[["raw_rows", "null_pickup", "null_zone", "outside_month", "unmatched_zone",
                              "non_manhattan", "manhattan_kept"]].sum().to_string())
    print(f"\ngrid: {len(grid):,d} cells, {grid.y.sum():,d} trips, zero cells {(grid.y == 0).mean():.2%}")
    print(f"dst_dup cells: {int(grid.dst_dup.sum())}")
    sus = hours[hours.suspect_outage]
    print(f"suspect-outage hours (non-holiday, total < {OUTAGE_RATIO:.0%} of weekday-hour median or 0): {len(sus)}")
    if len(sus):
        print(sus.sort_values("ts").head(40).to_string(index=False))
    hl = hours[hours.holiday_low]
    print(f"holiday-low hours (same rule, on holidays; kept as data): {len(hl)}")
    if len(hl):
        print(hl.sort_values("ts")[["ts", "manhattan_total", "ratio_to_median"]].round({"ratio_to_median": 3}).to_string(index=False))
    print("\nzones with zero trips in a whole year:")
    print(zones[zones.total == 0][["year", "zone", "zone_name"]].to_string(index=False) or "none")
    print("\nholiday completeness:")
    print(hol.to_string(index=False))


if __name__ == "__main__":
    main()
