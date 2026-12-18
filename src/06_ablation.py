"""E3 feature ablation on the three development folds (plan sections 5-7).

Usage: python3 src/06_ablation.py

Same LightGBM settings for every feature set: the values chosen for R in src/04_baselines.py
(63 leaves, min 200 samples per leaf, 1000 trees, learning rate 0.05, L1, seed 42).
Only the feature set changes.

Sets: A, B (top-k by in-fold association), R, R+F, C = R+F+S, C-F = R+S.
B: ranked on each fold's training rows only. Numeric candidates by |Spearman rho|, discrete
candidates by mutual information (60,000-row sample, seed 42); the two rankings are
interleaved (numeric first) until k = len(R) = 12 features.

Outputs in data/results/: ablation_metrics.csv, ablation_predictions.parquet,
ablation_setB.csv, ablation_info.json
"""
import json
import os
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.feature_selection import mutual_info_regression

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from features import (CAT_A, CAT_F, FEAT_A, FEAT_C, FEAT_F, FEAT_R, FEAT_S,  # noqa: E402
                      build_features, model_rows)
from metrics import evaluate  # noqa: E402

OUT = os.path.join(ROOT, "data", "results")
SEED = 42
FOLDS = [([2017, 2018, 2019], 2022), ([2017, 2018, 2019, 2022], 2023), ([2017, 2018, 2019, 2022, 2023], 2024)]
PARAMS = dict(num_leaves=63, min_child_samples=200, n_estimators=1000)
DISCRETE = set(CAT_A + CAT_F)
K = len(FEAT_R)


def fit_predict(tr, te, feats, zones):
    def frame(df):
        x = df[feats].copy()
        if "zone" in feats:
            x["zone"] = pd.Categorical(x["zone"], categories=zones)
        return x

    m = lgb.LGBMRegressor(objective="l1", learning_rate=0.05, random_state=SEED, deterministic=True,
                          force_row_wise=True, n_jobs=-1, verbose=-1, **PARAMS)
    m.fit(frame(tr), tr.y, categorical_feature=["zone"] if "zone" in feats else "auto")
    return np.clip(m.predict(frame(te)), 0, None)


def select_b(tr):
    num = [c for c in FEAT_C if c not in DISCRETE]
    cat = [c for c in FEAT_C if c in DISCRETE]
    rho = {c: abs(spearmanr(tr[c], tr.y)[0]) for c in num}
    rho = {c: (0.0 if np.isnan(v) else v) for c, v in rho.items()}
    rng = np.random.default_rng(SEED)
    s = tr.iloc[rng.choice(len(tr), min(60_000, len(tr)), replace=False)]
    mi = dict(zip(cat, mutual_info_regression(s[cat], s.y, discrete_features=True, random_state=SEED)))
    rn = sorted(num, key=lambda c: -rho[c])
    rc = sorted(cat, key=lambda c: -mi[c])
    chosen = []
    while len(chosen) < K:
        for lst in (rn, rc):
            if lst and len(chosen) < K:
                chosen.append(lst.pop(0))
    scores = [{"feature": c, "score": rho.get(c, mi.get(c)), "kind": "spearman" if c in rho else "MI",
               "chosen": c in chosen} for c in FEAT_C]
    return chosen, scores


def main():
    t0 = time.time()
    grid = pd.read_parquet(os.path.join(ROOT, "data", "processed", "grid_dev.parquet"))
    feat = build_features(grid)
    data = feat[model_rows(feat)].reset_index(drop=True)
    zones = sorted(data.zone.unique())
    assert (data.hsi_max_src_year < data.year).all()
    print(f"model rows {len(data):,d}; features: R {len(FEAT_R)}, F {len(FEAT_F)}, S {len(FEAT_S)}, C {len(FEAT_C)}")

    sets = {"A": FEAT_A, "R": FEAT_R, "R+F": FEAT_R + FEAT_F, "C": FEAT_C, "C-F": FEAT_R + FEAT_S}
    metrics, preds, bsel = [], [], []
    for train_years, test_year in FOLDS:
        tr, te = data[data.year.isin(train_years)], data[data.year == test_year].copy()
        b, scores = select_b(tr)
        bsel += [dict(test_year=test_year, **s) for s in scores]
        print(f"\nfold -> {test_year}; Set B: {b}", flush=True)
        fold_sets = {"A": sets["A"], "B": b, **{k: v for k, v in sets.items() if k != "A"}}
        for name, feats in fold_sets.items():
            t = time.time()
            te[name] = fit_predict(tr, te, feats, zones)
            print(f"  {name:4s} {len(feats):2d} features  {time.time() - t:5.1f}s", flush=True)
        names = list(fold_sets)
        metrics.append(evaluate(te, names, test_year))
        preds.append(te[["year", "zone", "ts", "y"] + names])
        x = metrics[-1]
        print(x[x.period == "christmas"][["method", "MAE", "WAPE", "bias", "top14_cov"]].round(3).to_string(index=False))

    met = pd.concat(metrics)
    met.to_csv(os.path.join(OUT, "ablation_metrics.csv"), index=False)
    pd.concat(preds).to_parquet(os.path.join(OUT, "ablation_predictions.parquet"), index=False)
    pd.DataFrame(bsel).to_csv(os.path.join(OUT, "ablation_setB.csv"), index=False)
    info = {"params": PARAMS, "learning_rate": 0.05, "objective": "l1", "seed": SEED, "k_setB": K,
            "lightgbm": lgb.__version__, "runtime_s": round(time.time() - t0, 1)}
    with open(os.path.join(OUT, "ablation_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    print(json.dumps(info))


if __name__ == "__main__":
    main()
