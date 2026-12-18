"""Permutation importance and TreeSHAP for model C (plan section 7, "explanation method").

Usage: python3 src/08_importance.py

Development run on the three folds (2022-2024). The plan's headline numbers come from the
2025 test, which is run once after the design freeze with the same functions.

Model: C (23 features), fixed LightGBM settings from src/06_ablation.py, refit per fold.

Permutation importance
- One feature (or one feature group) is shuffled across all of the test year's model rows
  (Nov-Dec), then MAE is measured on the evaluation period. Shuffling over the whole test year
  rather than inside Dec 24-25 matters: inside the holiday, flags such as is_xmas take only one
  or two values, so a within-holiday shuffle would hide exactly the information being tested.
- Importance = MAE(shuffled) - MAE(original), trips / zone / hour. 5 shuffles (seeds 42..46),
  averaged.
- 95% CI: hourly series d_t = mean over zones of |e_shuffled| - |e_original|; on Dec 24 and
  Dec 25 separately, 6-hour circular moving-block bootstrap, 4 blocks per day, both days pooled
  and averaged; 1,000 resamples, seed 42; percentile interval. Same scheme as the main test.
- Groups (correlated features cover for each other when shuffled one at a time):
  base calendar, recent volume, daily/weekly cycle, holiday calendar (F), HSI (S).
  A group is shuffled with one row permutation applied to all its columns, which keeps the
  within-group relations intact.

TreeSHAP: signed contribution of each group on Dec 24-25 vs the paired days (-7, -14),
averaged over zones, per 6-hour block; plus three representative zones.

Outputs in data/results/: importance.csv, importance_hourly.parquet, shap_groups.csv,
shap_zones.csv, importance_info.json
"""
import json
import os
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from features import FEAT_C, FEAT_F, FEAT_S, build_features, model_rows  # noqa: E402
from metrics import periods  # noqa: E402

OUT = os.path.join(ROOT, "data", "results")
SEED = 42
N_SHUFFLE = 5
N_BOOT = 1000
BLOCK = 6
FOLDS = [([2017, 2018, 2019], 2022), ([2017, 2018, 2019, 2022], 2023), ([2017, 2018, 2019, 2022, 2023], 2024)]
PARAMS = dict(num_leaves=63, min_child_samples=200, n_estimators=1000)
GROUPS = {
    "base calendar": ["zone", "month", "day", "dow", "hour"],
    "recent volume": ["lag2", "roll6_mean", "roll6_std", "recent_vs_lastweek"],
    "daily/weekly cycle": ["lag24", "lag168", "week4_mean"],
    "holiday calendar (F)": FEAT_F,
    "HSI (S)": FEAT_S,
}
assert sorted(sum(GROUPS.values(), [])) == sorted(FEAT_C)
GROUP_OF = {f: g for g, fs in GROUPS.items() for f in fs}
SHAP_ZONES = {161: "Midtown Center", 230: "Times Sq/Theatre District", 236: "Upper East Side North"}


def frame(df, zones):
    x = df[FEAT_C].copy()
    x["zone"] = pd.Categorical(x["zone"], categories=zones)
    return x


def fit(tr, zones, params=PARAMS):
    m = lgb.LGBMRegressor(objective="l1", learning_rate=0.05, random_state=SEED, deterministic=True,
                          force_row_wise=True, n_jobs=-1, verbose=-1, **params)
    m.fit(frame(tr, zones), tr.y, categorical_feature=["zone"])
    return m


def predict(m, x):
    return np.clip(m.predict(x), 0, None)


def hourly_abs_diff(te, ev_mask, pred_new, pred_base):
    """Per-hour mean over zones of |e_new| - |e_base| on the evaluation rows."""
    s = te.loc[ev_mask, ["ts", "y"]].copy()
    s["d"] = np.abs(pred_new[ev_mask] - s.y.values) - np.abs(pred_base[ev_mask] - s.y.values)
    return s.groupby("ts").d.mean()


def block_bootstrap(d_hourly, rng, n_boot=N_BOOT, block=BLOCK):
    """d_hourly: Series indexed by ts covering whole days. Circular 6-h blocks, per day."""
    days = [g.values for _, g in d_hourly.groupby(d_hourly.index.date)]
    nb = 24 // block
    out = np.empty(n_boot)
    for b in range(n_boot):
        draws = []
        for v in days:
            n = len(v)
            starts = rng.integers(0, n, nb)
            idx = (starts[:, None] + np.arange(block)[None, :]) % n
            draws.append(v[idx].ravel())
        out[b] = np.concatenate(draws).mean()
    return out


def fold_importance(m, te, zones, test_year, n_boot=N_BOOT):
    """Permutation importance (Christmas CI) and TreeSHAP for one fitted model C and test year.
    te: the test year's model rows, index 0..n-1. Returns rows, hourly, shap_groups, shap_zones."""
    targets = [(f, [f]) for f in FEAT_C] + [(f"[group] {g}", fs) for g, fs in GROUPS.items()]
    rows, hourly, shap_g, shap_z = [], [], [], []
    x = frame(te, zones)
    base = predict(m, x)
    date = te.ts.dt.date
    per = periods(test_year)
    masks = {p: date.isin(per[p]).values for p in ("christmas", "thanksgiving", "dec_other")}
    base_mae = {p: np.abs(base[k] - te.y.values[k]).mean() for p, k in masks.items()}
    print(f"\nfold -> {test_year}: base MAE christmas {base_mae['christmas']:.3f}", flush=True)

    for name, cols in targets:
        preds = []
        for r in range(N_SHUFFLE):
            perm = np.random.default_rng(SEED + r).permutation(len(te))
            xp = x.copy()
            for c in cols:
                xp[c] = x[c].values[perm]
            if "zone" in cols:
                xp["zone"] = pd.Categorical(xp["zone"], categories=zones)
            preds.append(predict(m, xp))
        row = {"year": test_year, "target": name, "kind": "group" if name.startswith("[group]") else "feature",
               "group": name[8:] if name.startswith("[group]") else GROUP_OF[name]}
        for p, k in masks.items():
            row[f"imp_{p}"] = np.mean([np.abs(pp[k] - te.y.values[k]).mean() for pp in preds]) - base_mae[p]
        d = sum(hourly_abs_diff(te, masks["christmas"], pp, base) for pp in preds) / N_SHUFFLE
        boot = block_bootstrap(d, np.random.default_rng(SEED), n_boot=n_boot)
        row["ci_lo"], row["ci_hi"] = np.percentile(boot, [2.5, 97.5])
        row["imp_check"] = d.mean()
        rows.append(row)
        hourly.append(pd.DataFrame({"year": test_year, "target": name, "ts": d.index, "d": d.values}))
        print(f"  {name:32s} xmas {row['imp_christmas']:+.3f} [{row['ci_lo']:+.3f}, {row['ci_hi']:+.3f}]"
              f"  tg {row['imp_thanksgiving']:+.3f}  dec {row['imp_dec_other']:+.3f}", flush=True)

    # TreeSHAP on Christmas and its paired days
    sel = masks["christmas"] | date.isin(per["christmas_paired"]).values
    sub = te[sel].reset_index(drop=True)
    contrib = m.predict(x[sel], pred_contrib=True)  # last column = expected value
    cdf = pd.DataFrame(contrib[:, :-1], columns=FEAT_C)
    gdf = pd.DataFrame({g: cdf[fs].sum(axis=1) for g, fs in GROUPS.items()})
    gdf["expected"] = contrib[:, -1]
    gdf["pred_raw"] = contrib.sum(axis=1)
    gdf["day"] = np.where(sub.ts.dt.date.isin(per["christmas"]).values, "holiday", "paired")
    gdf["date"] = sub.ts.dt.strftime("%m-%d").values
    gdf["block"] = (sub.ts.dt.hour // 6 * 6).values
    gdf["zone"], gdf["y"], gdf["year"] = sub.zone.values, sub.y.values, test_year
    num = list(GROUPS) + ["expected", "pred_raw", "y"]
    shap_g.append(gdf.groupby(["year", "day", "block"])[num].mean().reset_index())
    shap_z.append(gdf[gdf.zone.isin(SHAP_ZONES) & (gdf.day == "holiday")]
                  .groupby(["year", "zone", "date", "block"])[num].mean().reset_index())

    return rows, hourly, shap_g, shap_z


def main():
    t0 = time.time()
    grid = pd.read_parquet(os.path.join(ROOT, "data", "processed", "grid_dev.parquet"))
    feat = build_features(grid)
    data = feat[model_rows(feat)].reset_index(drop=True)
    zones = sorted(data.zone.unique())

    rows, hourly, shap_g, shap_z = [], [], [], []
    for train_years, test_year in FOLDS:
        tr, te = data[data.year.isin(train_years)], data[data.year == test_year].reset_index(drop=True)
        m = fit(tr, zones)
        r, h, g, z = fold_importance(m, te, zones, test_year)
        rows += r; hourly += h; shap_g += g; shap_z += z

    imp = pd.DataFrame(rows)
    assert np.allclose(imp.imp_check, imp.imp_christmas, atol=1e-6)
    imp = imp.drop(columns="imp_check")
    imp["ci_excl_0"] = (imp.ci_lo > 0) | (imp.ci_hi < 0)
    imp.to_csv(os.path.join(OUT, "importance.csv"), index=False)
    pd.concat(hourly).to_parquet(os.path.join(OUT, "importance_hourly.parquet"), index=False)
    sg = pd.concat(shap_g)
    sg.round(4).to_csv(os.path.join(OUT, "shap_groups.csv"), index=False)
    sz = pd.concat(shap_z)
    sz["zone_name"] = sz.zone.map(SHAP_ZONES)
    sz.round(4).to_csv(os.path.join(OUT, "shap_zones.csv"), index=False)

    summ = imp.groupby(["target", "kind", "group"], sort=False).agg(
        xmas=("imp_christmas", "mean"), xmas_min=("imp_christmas", "min"),
        years_ci_excl_0=("ci_excl_0", "sum"), tg=("imp_thanksgiving", "mean"),
        dec=("imp_dec_other", "mean")).reset_index().sort_values(["kind", "xmas"], ascending=[False, False])
    pd.set_option("display.width", 200)
    print("\n== 3-fold mean, christmas ==\n" + summ.round(3).to_string(index=False))
    info = {"model": "C", "params": PARAMS, "n_shuffle": N_SHUFFLE, "n_boot": N_BOOT, "block_h": BLOCK,
            "seed": SEED, "lightgbm": lgb.__version__, "runtime_s": round(time.time() - t0, 1)}
    with open(os.path.join(OUT, "importance_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    print(json.dumps(info))


if __name__ == "__main__":
    main()
