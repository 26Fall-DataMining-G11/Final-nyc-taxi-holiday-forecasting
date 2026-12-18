"""Feature construction (plan section 5: sets A, R, F and S).

Prediction setting: the forecast for target hour t = [t, t+1h) is issued at t-1h, so the
newest completed hour is [t-2h, t-1h): every history feature uses y at t-2 or earlier.

History is built per year from that year's Oct-Dec grid only (no cross-year history).
The grid is complete (every zone x wall-clock hour), so a shift by k rows within a
zone-year equals a join on the time key t - k hours.

DST: on the November DST-end day the 01:00 wall-clock cell holds two real hours.
`dst_dependent` marks rows whose target or any history cell used by sets A/R is that cell.

F (holiday calendar) depends only on the target timestamp. S (HSI) for target year Y uses
only grid cells of years strictly before Y (see build_hsi).
"""
import datetime as dt

import numpy as np
import pandas as pd

LAGS_A = [2, 24, 168]
ROLL_LAGS = list(range(2, 8))          # last 6 completed hours: t-2 ... t-7
WEEK_LAGS = [168, 336, 504, 672]       # same hour in the previous 4 weeks
RECENT_REF = 170                       # y(t-2) vs. the same hour one week earlier, y(t-170)
ALL_LAGS = sorted(set(LAGS_A + ROLL_LAGS + WEEK_LAGS + [RECENT_REF]))

CAT_A = ["zone", "month", "day", "dow", "hour"]
FEAT_A = CAT_A + [f"lag{k}" for k in LAGS_A]
FEAT_R = FEAT_A + ["roll6_mean", "roll6_std", "week4_mean", "recent_vs_lastweek"]
FEAT_F = ["is_xmas_eve", "is_xmas", "is_tg", "is_tg_next", "days_to_holiday", "pre_holiday_weekend",
          "hol_block", "holiday_weekend", "holiday_eve_night"]
FEAT_S = ["hsi", "hsi_years"]
CAT_F = ["is_xmas_eve", "is_xmas", "is_tg", "is_tg_next", "pre_holiday_weekend", "hol_block",
         "holiday_weekend", "holiday_eve_night"]   # treated as discrete when ranking for Set B
FEAT_C = FEAT_R + FEAT_F + FEAT_S

HSI_SMOOTH = 20          # trips; plan section 5
BLOCK_HOURS = 6
HOLIDAY_KINDS = ["xmas_eve", "xmas", "tg", "tg_next"]   # code 1..4; 0 = not a holiday


def thanksgiving(year):
    d = dt.date(year, 11, 1)
    return d + dt.timedelta(days=(3 - d.weekday()) % 7 + 21)


def holiday_dates(year):
    tg = thanksgiving(year)
    return {"xmas_eve": dt.date(year, 12, 24), "xmas": dt.date(year, 12, 25),
            "tg": tg, "tg_next": tg + dt.timedelta(days=1)}


def holiday_kind(dates: pd.Series, years: pd.Series) -> pd.Series:
    """0 = none, 1..4 = position in HOLIDAY_KINDS, for each target date."""
    out = np.zeros(len(dates), dtype="int64")
    for y in years.unique():
        hd = holiday_dates(int(y))
        m = (years == y).values
        for i, k in enumerate(HOLIDAY_KINDS, start=1):
            out[m & (dates == hd[k]).values] = i
    return pd.Series(out, index=dates.index)


def add_calendar(out: pd.DataFrame) -> None:
    """Set F, in place. Uses the target timestamp only."""
    date = out.ts.dt.date
    kind = holiday_kind(date, out.year)
    for i, k in enumerate(HOLIDAY_KINDS, start=1):
        out[f"is_{k}"] = (kind == i).astype("int8")
    out["block"] = out.hour // BLOCK_HOURS
    out["hol_block"] = np.where(kind > 0, (kind - 1) * 4 + out.block, -1)
    out["holiday_weekend"] = ((kind > 0) & (out.dow >= 5)).astype("int8")

    days = np.full(len(out), 99, dtype="int64")
    pre_wkd = np.zeros(len(out), dtype="int8")
    eve_night = np.zeros(len(out), dtype="int8")
    for y in out.year.unique():
        m = (out.year == y).values
        hd = holiday_dates(int(y))
        dd = pd.to_datetime(date[m])
        for d in hd.values():
            diff = (dd - pd.Timestamp(d)).dt.days.values
            cur = days[m]
            days[m] = np.where(np.abs(diff) < np.abs(cur), diff, cur)
        for first in (hd["xmas_eve"], hd["tg"]):   # first day of each holiday pair
            f = pd.Timestamp(first)
            delta = (f - dd).dt.days.values
            pre_wkd[m] |= ((delta >= 1) & (delta <= 7) & (dd.dt.dayofweek.values >= 5)).astype("int8")
            ts = out.ts[m]
            eve_night[m] |= ((ts >= f - pd.Timedelta(hours=6)) & (ts < f + pd.Timedelta(hours=4))).values.astype("int8")
    out["days_to_holiday"] = np.clip(days, -14, 14)
    out["pre_holiday_weekend"] = pre_wkd
    out["holiday_eve_night"] = eve_night


def build_hsi(grid: pd.DataFrame, smooth: float = HSI_SMOOTH) -> pd.DataFrame:
    """Historical holiday sensitivity index per (year, holiday kind, zone, 6-h block).

    For target year Y and holiday day kind k: over every grid year Y' < Y,
      H = sum of trips on the kind-k day of Y' in that zone and block,
      N = sum over Y' of the mean of the same block 7 and 14 days earlier,
      HSI = (H - N) / (N + smooth).
    The target year's own paired days are never used.
    """
    g = grid[["year", "zone", "ts", "y"]].copy()
    g["date"] = g.ts.dt.date
    g["block"] = g.ts.dt.hour // BLOCK_HOURS
    tot = g.groupby(["year", "zone", "date", "block"]).y.sum()
    years = sorted(g.year.unique())
    per_year = []
    for y in years:
        for k, d in holiday_dates(int(y)).items():
            h = tot.xs((y, d), level=("year", "date"))
            p = (tot.xs((y, d - dt.timedelta(days=7)), level=("year", "date")) +
                 tot.xs((y, d - dt.timedelta(days=14)), level=("year", "date"))) / 2
            per_year.append(pd.DataFrame({"src_year": y, "kind": k, "H": h, "N": p}).reset_index())
    py = pd.concat(per_year, ignore_index=True)
    rows = []
    for y in years:
        hist = py[py.src_year < y]
        if hist.empty:
            continue
        agg = hist.groupby(["kind", "zone", "block"]).agg(H=("H", "sum"), N=("N", "sum"),
                                                          hsi_years=("src_year", "nunique"),
                                                          hsi_max_src_year=("src_year", "max")).reset_index()
        agg["year"] = y
        rows.append(agg)
    cols = ["year", "kind_code", "zone", "block", "hsi", "hsi_years", "hsi_max_src_year"]
    if not rows:   # a single year: no history anywhere
        return pd.DataFrame({c: pd.Series(dtype="int64" if c != "hsi" else "float64") for c in cols})
    hsi = pd.concat(rows, ignore_index=True)
    hsi["hsi"] = (hsi.H - hsi.N) / (hsi.N + smooth)
    hsi["kind_code"] = hsi.kind.map({k: i for i, k in enumerate(HOLIDAY_KINDS, start=1)})
    return hsi[["year", "kind_code", "zone", "block", "hsi", "hsi_years", "hsi_max_src_year"]]


def add_hsi(out: pd.DataFrame, grid: pd.DataFrame, smooth: float = HSI_SMOOTH) -> None:
    """Set S, in place. Non-holiday rows and rows without history get 0."""
    kind = holiday_kind(out.ts.dt.date, out.year)
    key = pd.DataFrame({"year": out.year.values, "kind_code": kind.values, "zone": out.zone.values,
                        "block": out.block.values})
    m = key.merge(build_hsi(grid, smooth), on=["year", "kind_code", "zone", "block"], how="left")
    out["hsi"] = m.hsi.fillna(0).values
    out["hsi_years"] = m.hsi_years.fillna(0).astype("int64").values
    out["hsi_max_src_year"] = m.hsi_max_src_year.fillna(-1).astype("int64").values


def build_features(grid: pd.DataFrame, smooth: float = HSI_SMOOTH) -> pd.DataFrame:
    """grid: columns year, zone, ts, y, dst_dup. Returns one row per input row with features."""
    g = grid.sort_values(["year", "zone", "ts"]).reset_index(drop=True)
    by = g.groupby(["year", "zone"], sort=False)
    y = g["y"].astype("float64")
    dst = g["dst_dup"].astype(bool)

    out = g[["year", "zone", "ts", "y", "dst_dup"]].copy()
    out["month"] = g.ts.dt.month
    out["day"] = g.ts.dt.day
    out["dow"] = g.ts.dt.dayofweek
    out["hour"] = g.ts.dt.hour

    lag = {}
    dst_dep = dst.copy()
    for k in ALL_LAGS:
        lag[k] = by["y"].shift(k).astype("float64")
        dst_dep |= by["dst_dup"].shift(k).fillna(False).astype(bool)
    for k in LAGS_A:
        out[f"lag{k}"] = lag[k]

    roll = np.column_stack([lag[k] for k in ROLL_LAGS])
    out["roll6_mean"] = roll.mean(axis=1)
    out["roll6_std"] = roll.std(axis=1, ddof=0)
    out["week4_mean"] = np.column_stack([lag[k] for k in WEEK_LAGS]).mean(axis=1)
    out["recent_vs_lastweek"] = np.log1p(lag[2]) - np.log1p(lag[RECENT_REF])

    out["history_complete"] = np.isfinite(np.column_stack([lag[k] for k in ALL_LAGS])).all(axis=1)
    out["dst_dependent"] = dst_dep
    del y
    add_calendar(out)
    add_hsi(out, g, smooth)
    return out


def model_rows(feat: pd.DataFrame) -> pd.Series:
    """Rows usable as targets: Nov-Dec, full history, not touching the DST duplicate hour."""
    return feat.month.isin([11, 12]) & feat.history_complete & ~feat.dst_dependent
