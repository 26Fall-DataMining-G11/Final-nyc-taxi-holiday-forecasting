"""Checks added after the 2025 test. Part 1 refits on the development folds only (never 2025);
part 2 reads the saved 2025 predictions and refits nothing.

1. Is the choice at the edge of the tree grid harmless? R and C at 500, 1000 and 2000 trees.
2. What the gain means for dispatch: cars misjudged, and the 14 recommended zones.
Usage: python3 src/15_robustness.py
"""
import importlib.util
import os
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "results", "robustness")
spec = importlib.util.spec_from_file_location("abl", os.path.join(ROOT, "src", "06_ablation.py"))
abl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(abl)
TREES = [500, 1000, 2000]


def part1():
    grid = pd.read_parquet(os.path.join(ROOT, "data/processed/grid_dev.parquet"))
    feat = abl.build_features(grid)
    data = feat[abl.model_rows(feat)].reset_index(drop=True)
    assert data.year.max() == 2024
    zones = sorted(data.zone.unique())
    rows = []
    for train_years, y in abl.FOLDS:
        tr, te = data[data.year.isin(train_years)], data[data.year == y].copy()
        for name, feats in {"R": abl.FEAT_R, "C": abl.FEAT_C}.items():
            t0 = time.time()

            def frame(d):
                x = d[feats].copy()
                x["zone"] = pd.Categorical(x["zone"], categories=zones)
                return x

            m = lgb.LGBMRegressor(objective="l1", learning_rate=0.05, random_state=abl.SEED, deterministic=True,
                                  force_row_wise=True, n_jobs=-1, verbose=-1, num_leaves=63,
                                  min_child_samples=200, n_estimators=max(TREES))
            m.fit(frame(tr), tr.y, categorical_feature=["zone"])
            x = frame(te)
            for n in TREES:
                te[name] = np.clip(m.predict(x, num_iteration=n), 0, None)
                e = abl.evaluate(te, [name], y)
                rows += [dict(year=y, set=name, trees=n, period=r.period, MAE=r.MAE) for r in e.itertuples()]
            print(y, name, round(time.time() - t0), "s", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(OUT, "trees.csv"), index=False)
    print(d.groupby(["period", "trees", "set"]).MAE.mean().unstack().round(3).loc[["christmas", "dec_other"]])


def part2():
    p = pd.read_parquet(os.path.join(ROOT, "data/results/final/predictions.parquet"))
    p = p[p.ts.dt.strftime("%m-%d").isin(["12-24", "12-25"])].copy()
    h = p.groupby("ts")
    out = {}
    for m in ["lgbm_R", "C"]:
        out[f"misjudged_per_hour_{m}"] = (p[m] - p.y).abs().groupby(p.ts).sum().mean()
        top = p[h[m].rank(ascending=False, method="first") <= 14]
        act = p[h["y"].rank(ascending=False, method="first") <= 14]
        out[f"overlap_top14_{m}"] = len(top.merge(act, on=["ts", "zone"])) / top.ts.nunique()
        out[f"mae_in_top14_{m}"] = (top[m] - top.y).abs().mean()
        out[f"over_in_top14_{m}"] = (top[m] - top.y).clip(lower=0).groupby(top.ts).sum().mean()
        out[f"short_in_top14_{m}"] = (top.y - top[m]).clip(lower=0).groupby(top.ts).sum().mean()
    s = pd.Series(out)
    s.round(4).to_csv(os.path.join(OUT, "dispatch.csv"), header=["value"])
    print(s.round(2).to_string())


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    part2()
    part1()
