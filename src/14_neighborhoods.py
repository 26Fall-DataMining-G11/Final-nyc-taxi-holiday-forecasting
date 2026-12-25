"""Exploratory, after the 2025 test: does a neighborhood's restaurant mix explain how much taxi demand it keeps on Dec 25?

Joins NYC DOHMH restaurant inspections (counts per census tract) to the taxi zones. Nothing here
enters any forecasting model. Usage: python3 src/14_neighborhoods.py
"""
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from shapely.geometry import Point, shape

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXT = os.path.join(ROOT, "data", "external")
OUT = os.path.join(ROOT, "data", "results", "neighborhoods")
PERIODS = {"2017-19": [2017, 2018, 2019], "2022-24": [2022, 2023, 2024], "2025": [2025]}
MIN_REST, MIN_TRIPS, B, SEED = 10, 100, 10000, 42


def zone_shares():
    fc = json.load(open(os.path.join(EXT, "taxi_zones_manhattan.geojson")))
    poly = {f["properties"]["LocationID"]: shape(f["geometry"]).buffer(0) for f in fc["features"]}
    t = pd.read_csv(os.path.join(EXT, "restaurants_by_tract.csv"), dtype={"census_tract": str})
    # a tract goes to the zone holding the mean position of its restaurants, or the nearest one
    t["zone"] = [min(poly, key=lambda k: poly[k].distance(Point(x, y))) for x, y in zip(t.lon, t.lat)]
    z = t.groupby("zone")[["restaurants", "chinese", "italian", "latin"]].sum()
    for c in ["chinese", "italian", "latin"]:
        z[c + "_share"] = 100 * z[c] / z.restaurants
    z["north"] = pd.Series({k: p.centroid.y for k, p in poly.items()})
    return z


def zone_demand():
    g = pd.read_parquet(os.path.join(ROOT, "data/processed/grid_with_test.parquet"))
    g["day"] = g.ts.dt.normalize()
    d = g.groupby(["year", "zone", "day"]).y.sum().reset_index()
    md = d.day.dt.strftime("%m-%d")
    x = d[md == "12-25"].set_index(["zone", "year"]).y
    n = d[md.isin(["12-11", "12-18"])].groupby(["zone", "year"]).y.mean()   # same weekday, 14 and 7 days before
    nov = d[(d.day.dt.month == 11) & (d.day.dt.day <= 20)]                   # ordinary weeks only
    we = nov.day.dt.dayofweek >= 5
    wk = nov[we].groupby(["zone", "year"]).y.mean() / nov[~we].groupby(["zone", "year"]).y.mean()
    return x, n, wk


BLOCKS = {"00-06": (0, 6), "06-11": (6, 11), "11-17": (11, 17), "17-23": (17, 23)}


def hourly_kept(zones):
    """Dec 25 pickups over normal, by time of day: Chinatown against all other zones in the sample."""
    g = pd.read_parquet(os.path.join(ROOT, "data/processed/grid_with_test.parquet"))
    g = g[g.zone.isin(zones)]
    md, h, ct = g.ts.dt.strftime("%m-%d"), g.ts.dt.hour, g.zone == 45
    rows = []
    for p, ys in PERIODS.items():
        for b, (lo, hi) in BLOCKS.items():
            m = g.year.isin(ys) & (h >= lo) & (h < hi)
            k = lambda w: g[m & w & (md == "12-25")].y.sum() / (g[m & w & md.isin(["12-11", "12-18"])].y.sum() / 2)
            rows.append(dict(period=p, block=b, chinatown=k(ct), other=k(~ct)))
    return pd.DataFrame(rows)


def partial(a, b, ctrl):
    r = lambda v: rankdata(v)
    X = np.column_stack([np.ones(len(a))] + [r(c) for c in ctrl])
    e = lambda v: r(v) - X @ np.linalg.lstsq(X, r(v), rcond=None)[0]
    return np.corrcoef(e(a), e(b))[0, 1]


def perm_p(a, b, ctrl, rng):
    """Permutation p for the partial rank correlation (shuffles the residuals of a)."""
    r = rankdata
    X = np.column_stack([np.ones(len(a))] + [r(c) for c in ctrl])
    e = lambda v: r(v) - X @ np.linalg.lstsq(X, r(v), rcond=None)[0]
    ea, eb = e(a), e(b)
    obs = abs(np.corrcoef(ea, eb)[0, 1])
    s = [abs(np.corrcoef(rng.permutation(ea), eb)[0, 1]) >= obs for _ in range(B)]
    return (1 + sum(s)) / (B + 1)


def boot_ci(a, b, rng):
    k = len(a)
    s = [spearmanr(a[i], b[i])[0] for i in (rng.integers(0, k, k) for _ in range(2000))]
    return np.percentile(s, [2.5, 97.5])


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(SEED)
    z = zone_shares()
    x, n, wk = zone_demand()
    ok = n.unstack().min(axis=1) >= MIN_TRIPS
    names = pd.read_csv(os.path.join(ROOT, "data/crz_zones.csv")).set_index("zone").name
    t = z[(z.restaurants >= MIN_REST) & z.index.map(ok).fillna(False)].copy()
    t.insert(0, "name", names)
    for p, ys in PERIODS.items():
        X, N = x.unstack()[ys].sum(axis=1), n.unstack()[ys].sum(axis=1)
        t["kept_" + p], t["vol_" + p] = X / N, N / len(ys)
        t["wkend_" + p] = wk.unstack()[ys].mean(axis=1)
        print(p, "Manhattan kept", round(X.sum() / N.sum(), 3))
    t.round(4).to_csv(os.path.join(OUT, "zones.csv"))
    hk = hourly_kept(t.index)
    hk.round(4).to_csv(os.path.join(OUT, "hours.csv"), index=False)
    print(hk.round(3).to_string())
    rows = []
    for p in PERIODS:
        k = t["kept_" + p].values
        ctrl = [t.north.values, np.log(t["vol_" + p].values), t["wkend_" + p].values]
        for c in ["chinese", "latin", "italian"]:
            s = t[c + "_share"].values
            for lab, m in {"all": np.ones(len(t), bool), "without Chinatown": t.index != 45,
                           "south of 96th St": t.north.values < 40.785}.items():
                r, q = spearmanr(s[m], k[m])
                lo, hi = boot_ci(s[m], k[m], rng)
                cc = [v[m] for v in ctrl]
                rows.append(dict(period=p, cuisine=c, zones=lab, n=m.sum(), rho=r, p=q, lo=lo, hi=hi,
                                 rho_north=partial(s[m], k[m], cc[:1]), rho_all=partial(s[m], k[m], cc),
                                 p_all=perm_p(s[m], k[m], cc, rng)))
        for lab, v in zip(["north", "volume", "weekend"], ctrl):
            print(p, lab, "rho with kept", round(spearmanr(v, k)[0], 2))
    r = pd.DataFrame(rows)
    r.round(6).to_csv(os.path.join(OUT, "correlations.csv"), index=False)
    pd.set_option("display.width", 200)
    print(r.round(3).to_string())
    print(t.sort_values("chinese_share")[["name", "restaurants", "chinese", "chinese_share", "latin_share", "italian_share", "kept_2017-19", "kept_2022-24", "kept_2025"]].round(2).to_string())


if __name__ == "__main__":
    main()
