"""Rule baselines, Ridge + R and LightGBM + R on the three development folds (plan section 6).

Usage: python3 src/04_baselines.py

Outer folds: train 2017-19 -> 2022; + 2022 -> 2023; + 2023 -> 2024.
Inner validation: the last training year; the earlier ones are fitted. Parameters are
chosen by inner-validation MAE over all Nov-Dec zone-hours (holiday MAE is reported, never
used to choose). The chosen setting is refitted on all training years and scored once on
the outer year. Every method is scored on exactly the same rows.

Outputs in data/results/: dev_predictions.parquet, dev_metrics.csv, tuning.csv, run_info.json
"""
import itertools
import json
import os
import platform
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from features import CAT_A, FEAT_R, build_features, model_rows  # noqa: E402
from metrics import evaluate  # noqa: E402

OUT = os.path.join(ROOT, "data", "results")
SEED = 42
FOLDS = [([2017, 2018, 2019], 2022), ([2017, 2018, 2019, 2022], 2023), ([2017, 2018, 2019, 2022, 2023], 2024)]
RIDGE_ALPHAS = [0.1, 1, 10, 100]
LGB_GRID = [dict(num_leaves=nl, min_child_samples=mc, n_estimators=nt)
            for nl, mc, nt in itertools.product([15, 31, 63], [50, 200], [200, 500, 1000])]
NUM_R = [c for c in FEAT_R if c not in CAT_A]


def mae(y, p):
    return float(np.mean(np.abs(np.clip(p, 0, None) - y)))


# ---- models -----------------------------------------------------------------------
def fit_ridge(df, feats, alpha):
    cats = [c for c in CAT_A if c in feats]
    nums = [c for c in feats if c not in cats]
    pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), cats),
                             ("num", StandardScaler(), nums)])
    m = make_pipeline(pre, Ridge(alpha=alpha))
    m.fit(df[feats], df.y)
    return m


def lgb_frame(df, feats):
    x = df[feats].copy()
    x["zone"] = pd.Categorical(x["zone"], categories=ZONES)
    return x


def fit_lgb(df, feats, params):
    m = lgb.LGBMRegressor(objective="l1", learning_rate=0.05, random_state=SEED, deterministic=True,
                          force_row_wise=True, n_jobs=-1, verbose=-1, **params)
    m.fit(lgb_frame(df, feats), df.y, categorical_feature=["zone"])
    return m


def predict(model, kind, df, feats):
    x = lgb_frame(df, feats) if kind == "lgb" else df[feats]
    return np.clip(model.predict(x), 0, None)


# ---- tuning -----------------------------------------------------------------------
def tune(data, train_years, kind, feats, grid):
    fit_years, val_year = train_years[:-1], train_years[-1]
    tr, va = data[data.year.isin(fit_years)], data[data.year == val_year]
    rows = []
    for params in grid:
        t0 = time.time()
        m = fit_ridge(tr, feats, **params) if kind == "ridge" else fit_lgb(tr, feats, params)
        rows.append({"kind": kind, "val_year": val_year, **params,
                     "val_MAE": mae(va.y.values, predict(m, kind, va, feats)), "fit_s": round(time.time() - t0, 1)})
        print(f"  tune {kind} {params} val{val_year} MAE {rows[-1]['val_MAE']:.4f}", flush=True)
    res = pd.DataFrame(rows)
    # lowest MAE; ties (within 1e-4) -> simpler: fewer leaves, more min samples, fewer trees / larger alpha
    best_mae = res.val_MAE.min()
    cand = res[res.val_MAE <= best_mae + 1e-4]
    if kind == "lgb":
        cand = cand.sort_values(["num_leaves", "n_estimators", "min_child_samples"], ascending=[True, True, False])
    else:
        cand = cand.sort_values("alpha", ascending=False)
    best = cand.iloc[0]
    keys = list(grid[0])
    return {k: (int(best[k]) if k != "alpha" else float(best[k])) for k in keys}, res


def main():
    global ZONES
    t_start = time.time()
    os.makedirs(OUT, exist_ok=True)
    grid = pd.read_parquet(os.path.join(ROOT, "data", "processed", "grid_dev.parquet"))
    feat = build_features(grid)
    data = feat[model_rows(feat)].reset_index(drop=True)
    ZONES = sorted(data.zone.unique())
    print(f"model rows: {len(data):,d} (excluded {len(feat[feat.month.isin([11, 12])]) - len(data):,d} "
          f"Nov-Dec rows touching the DST duplicate hour)")

    preds, metrics, tuning, chosen = [], [], [], []
    for train_years, test_year in FOLDS:
        print(f"\nfold: train {train_years} -> test {test_year}", flush=True)
        tr, te = data[data.year.isin(train_years)], data[data.year == test_year].copy()
        te["zone_mean"] = te.zone.map(tr.groupby("zone").y.mean())
        te["lag168"] = te.lag168
        te["lag2"] = te.lag2

        a, res = tune(data, train_years, "ridge", FEAT_R, [{"alpha": x} for x in RIDGE_ALPHAS])
        tuning.append(res.assign(test_year=test_year))
        t0 = time.time(); m = fit_ridge(tr, FEAT_R, **a); fit_s = time.time() - t0
        te["ridge_R"] = predict(m, "ridge", te, FEAT_R)
        chosen.append({"test_year": test_year, "method": "ridge_R", **a, "refit_s": round(fit_s, 1)})

        p, res = tune(data, train_years, "lgb", FEAT_R, LGB_GRID)
        tuning.append(res.assign(test_year=test_year))
        t0 = time.time(); m = fit_lgb(tr, FEAT_R, p); fit_s = time.time() - t0
        t1 = time.time(); te["lgbm_R"] = predict(m, "lgb", te, FEAT_R); pred_s = time.time() - t1
        chosen.append({"test_year": test_year, "method": "lgbm_R", **p,
                       "refit_s": round(fit_s, 1), "predict_s": round(pred_s, 2)})

        methods = ["zone_mean", "lag168", "lag2", "ridge_R", "lgbm_R"]
        metrics.append(evaluate(te, methods, test_year))
        preds.append(te[["year", "zone", "ts", "y"] + methods])
        x = metrics[-1]
        print(x[x.period == "christmas"][["method", "MAE", "WAPE", "bias", "top14_cov"]].round(3).to_string(index=False))

    pd.concat(preds).to_parquet(os.path.join(OUT, "dev_predictions.parquet"), index=False)
    met = pd.concat(metrics)
    met.to_csv(os.path.join(OUT, "dev_metrics.csv"), index=False)
    pd.concat(tuning).to_csv(os.path.join(OUT, "tuning.csv"), index=False)
    pd.DataFrame(chosen).to_csv(os.path.join(OUT, "chosen_params.csv"), index=False)

    # strongest baseline: equal-weight mean of the three folds' Christmas MAE
    xm = met[met.period == "christmas"].groupby("method").MAE.mean().sort_values()
    info = {"python": platform.python_version(), "lightgbm": lgb.__version__, "sklearn": sklearn.__version__,
            "pandas": pd.__version__, "numpy": np.__version__, "seed": SEED, "model_rows": len(data),
            "runtime_s": round(time.time() - t_start, 1), "christmas_MAE_3fold_mean": xm.round(4).to_dict(),
            "strongest_baseline": xm.index[0]}
    with open(os.path.join(OUT, "run_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
