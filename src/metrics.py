"""Evaluation periods and metrics (plan sections 2 and 7).

e = prediction - actual (positive = over-prediction).
MAE  trips / zone / hour.     WAPE = 100 * sum|e| / sum y.     bias = mean(e).
Top-14 coverage: each hour, the 14 zones with the highest prediction (ties: lower zone ID)
and their share of that hour's actual pickups; averaged over hours with a non-zero total.
Oracle = the same with zones ranked by the actual counts.
"""
import datetime as dt

import numpy as np
import pandas as pd

K = 14


def thanksgiving(year):
    d = dt.date(year, 11, 1)
    return d + dt.timedelta(days=(3 - d.weekday()) % 7 + 21)


def periods(year):
    xmas = [dt.date(year, 12, 24), dt.date(year, 12, 25)]
    tg = thanksgiving(year)
    return {
        "christmas": xmas,
        "christmas_paired": [d - dt.timedelta(days=w) for d in xmas for w in (7, 14)],
        "thanksgiving": [tg, tg + dt.timedelta(days=1)],
        "dec_other": [dt.date(year, 12, d) for d in range(1, 32) if d not in (24, 25)],
        "dec_all": [dt.date(year, 12, d) for d in range(1, 32)],
    }


def topk_coverage(df, pred_col, k=K):
    """df: zone, ts, y, pred_col. Returns (coverage, oracle) averaged over hours."""
    cov, orc = [], []
    for _, h in df.groupby("ts", sort=False):
        tot = h.y.sum()
        if tot == 0:
            continue
        p = h.sort_values([pred_col, "zone"], ascending=[False, True]).y.values[:k].sum()
        o = np.sort(h.y.values)[::-1][:k].sum()
        cov.append(p / tot)
        orc.append(o / tot)
    return float(np.mean(cov)), float(np.mean(orc))


def evaluate(df, methods, year):
    """df: rows of one test year with y, ts, zone and one prediction column per method."""
    rows = []
    date = df.ts.dt.date
    for pname, days in periods(year).items():
        s = df[date.isin(days)]
        for m in methods:
            e = s[m] - s.y
            cov, orc = topk_coverage(s, m)
            rows.append({"year": year, "period": pname, "method": m, "n": len(s),
                         "MAE": e.abs().mean(), "WAPE": 100 * e.abs().sum() / s.y.sum() if s.y.sum() else np.nan,
                         "bias": e.mean(), "top14_cov": 100 * cov, "top14_oracle": 100 * orc})
    return pd.DataFrame(rows)
