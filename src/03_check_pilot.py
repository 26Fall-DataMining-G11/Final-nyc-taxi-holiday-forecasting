"""Reproduce the 2024-12 pilot (plan section 1.2) from the dev grid.

Usage: python3 src/03_check_pilot.py
Expected: 3,250,896 trips, 51,336 cells, 8,150 zero cells, and the daily MAE/WAPE table.
Uses positional lags inside December only, exactly as the pilot SQL did.
"""
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
g = pd.read_parquet(os.path.join(ROOT, "data", "processed", "grid_dev.parquet"))
d = g[(g.ts >= "2024-12-01") & (g.ts < "2025-01-01")].sort_values(["zone", "ts"]).copy()
print(f"trips {d.y.sum():,d}  cells {len(d):,d}  zero cells {(d.y == 0).sum():,d} "
      f"({(d.y == 0).mean():.2%})  hours with any pickup {d[d.y > 0].ts.nunique()}")
rows = []
for k, name in [(168, "lag168"), (2, "lag2")]:
    d[name] = d.groupby("zone").y.shift(k) - d.y
for day in [10, 11, 17, 18, 24, 25]:
    s = d[d.ts.dt.day == day]
    rows.append({"day": day, "trips": int(s.y.sum()),
                 "MAE_lag168": round(s.lag168.abs().mean(), 3), "MAE_lag2": round(s.lag2.abs().mean(), 3),
                 "WAPE_lag168": round(100 * s.lag168.abs().sum() / s.y.sum(), 2),
                 "WAPE_lag2": round(100 * s.lag2.abs().sum() / s.y.sum(), 2),
                 "net_overest_lag168": int(s.lag168.sum())})
print(pd.DataFrame(rows).to_string(index=False))
