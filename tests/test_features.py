"""Leakage and alignment tests for src/features.py.

Run: python3 tests/test_features.py   (also works with pytest)

1. Truncation test (plan section 4.4): replacing every value at or after t-1h with noise
   must leave the features of target hour t unchanged.
2. Alignment: lag columns equal a join on the time key, not just a row shift.
3. DST: the duplicate 01:00 cell and rows that use it are excluded from modelling.
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from features import FEAT_R, build_features, model_rows  # noqa: E402

GRID = pd.read_parquet(os.path.join(ROOT, "data", "processed", "grid_dev.parquet"))
NUM = [c for c in FEAT_R if c not in ("zone", "month", "day", "dow", "hour")]


def test_truncation():
    rng = np.random.default_rng(42)
    sub = GRID[GRID.year == 2023]
    base = build_features(sub).set_index(["zone", "ts"])
    for t in pd.to_datetime(["2023-11-05 03:00", "2023-11-23 09:00", "2023-12-24 18:00",
                             "2023-12-25 00:00", "2023-12-31 23:00"]):
        noisy = sub.copy()
        future = noisy.ts >= t - pd.Timedelta(hours=1)
        noisy.loc[future, "y"] = rng.integers(0, 10_000, future.sum())
        f = build_features(noisy).set_index(["zone", "ts"])
        a = base.xs(t, level="ts")[NUM]
        b = f.xs(t, level="ts")[NUM]
        assert np.allclose(a.values, b.values, equal_nan=True), f"leak at {t}"


def test_time_key_alignment():
    sub = GRID[GRID.year == 2024]
    f = build_features(sub)
    y = sub.set_index(["zone", "ts"]).y
    s = f[f.ts == pd.Timestamp("2024-12-25 10:00")].set_index("zone")
    for k in (2, 24, 168):
        want = y.xs(pd.Timestamp("2024-12-25 10:00") - pd.Timedelta(hours=k), level="ts")
        assert (s[f"lag{k}"] == want.reindex(s.index)).all(), f"lag{k} misaligned"


def test_dst_excluded():
    f = build_features(GRID[GRID.year == 2024])
    rows = model_rows(f)
    dup = f.dst_dup
    assert dup.sum() == 69 and not (rows & dup).any()
    # one week after the duplicate hour, lag168 points at it -> excluded
    t = pd.Timestamp("2024-11-10 01:00")
    assert not rows[f.ts == t].any()
    assert rows[f.ts == pd.Timestamp("2024-11-10 02:00")].all()


def test_no_target_in_features():
    f = build_features(GRID[GRID.year == 2022])
    r = f[model_rows(f)]
    for c in NUM:
        assert not np.array_equal(r[c].values, r.y.values.astype(float)), c


def test_hsi_uses_only_earlier_years():
    """Replacing every value of year Y and later with noise must not change HSI of year Y."""
    rng = np.random.default_rng(7)
    base = build_features(GRID).set_index(["year", "zone", "ts"])
    for y in (2018, 2022, 2024):
        noisy = GRID.copy()
        later = noisy.year >= y
        noisy.loc[later, "y"] = rng.integers(0, 10_000, later.sum())
        f = build_features(noisy).set_index(["year", "zone", "ts"])
        a, b = base.xs(y, level="year"), f.xs(y, level="year")
        assert np.allclose(a.hsi.values, b.hsi.values), f"HSI of {y} uses year >= {y}"
        assert (a.hsi_years.values == b.hsi_years.values).all()
        assert (a.hsi_max_src_year.values < y).all(), f"source year >= {y}"
    # the first year has no history
    first = base.xs(2017, level="year")
    assert (first.hsi == 0).all() and (first.hsi_years == 0).all()


def test_hsi_value():
    """Recompute one cell by hand: 2024 Christmas Day, zone 161, 12:00-18:00."""
    import datetime as dt
    f = build_features(GRID)
    got = f[(f.zone == 161) & (f.ts == pd.Timestamp("2024-12-25 13:00"))].hsi.iloc[0]
    g = GRID[GRID.zone == 161].copy()
    g["date"], g["h"] = g.ts.dt.date, g.ts.dt.hour

    def block(y, d):
        return g[(g.year == y) & (g.date == d) & g.h.between(12, 17)].y.sum()

    H = N = 0
    for y in (2017, 2018, 2019, 2022, 2023):
        d = dt.date(y, 12, 25)
        H += block(y, d)
        N += (block(y, d - dt.timedelta(days=7)) + block(y, d - dt.timedelta(days=14))) / 2
    assert np.isclose(got, (H - N) / (N + 20)), (got, H, N)


def test_calendar_depends_on_timestamp_only():
    f = build_features(GRID[GRID.year == 2022])
    r = f[f.ts == pd.Timestamp("2022-11-24 02:00")].iloc[0]   # Thanksgiving 2022, 02:00
    assert r.is_tg == 1 and r.holiday_eve_night == 1 and r.days_to_holiday == 0 and r.hol_block == 8
    r = f[f.ts == pd.Timestamp("2022-12-24 12:00")].iloc[0]   # Christmas Eve 2022 was a Saturday
    assert r.is_xmas_eve == 1 and r.holiday_weekend == 1


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("pass", name)
