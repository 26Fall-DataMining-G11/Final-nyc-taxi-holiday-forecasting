"""HSI smoothing robustness on the development folds (plan section 5).

Usage: python3 src/10_hsi_smoothing.py

HSI = (H - N) / (N + s). The design value is s = 20 trips; this script refits models C and
C-F (= R + S, where HSI is the only holiday signal) with s in {5, 20, 50} and the fixed
LightGBM settings of src/06_ablation.py. s = 20 must reproduce the E3 numbers exactly.
Nothing here changes the design value: it is a robustness check, reported as is.

Outputs in data/results/: hsi_smoothing_metrics.csv, hsi_smoothing.log (via tee)
"""
import importlib
import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from features import FEAT_C, FEAT_R, FEAT_S, build_features, model_rows  # noqa: E402
from metrics import evaluate  # noqa: E402

abl = importlib.import_module("06_ablation")
OUT = os.path.join(ROOT, "data", "results")
SMOOTHS = [5, 20, 50]
SETS = {"C": FEAT_C, "C-F": FEAT_R + FEAT_S}


def main():
    t0 = time.time()
    grid = pd.read_parquet(os.path.join(ROOT, "data", "processed", "grid_dev.parquet"))
    rows = []
    hsi_stats = []
    for s in SMOOTHS:
        feat = build_features(grid, smooth=s)
        data = feat[model_rows(feat)].reset_index(drop=True)
        zones = sorted(data.zone.unique())
        hol = data[data.hsi_years > 0]
        hsi_stats.append({"smooth": s, "hsi_mean": hol.hsi.mean(), "hsi_p05": hol.hsi.quantile(0.05),
                          "hsi_p95": hol.hsi.quantile(0.95)})
        for train_years, test_year in abl.FOLDS:
            tr, te = data[data.year.isin(train_years)], data[data.year == test_year].copy()
            names = []
            for name, feats in SETS.items():
                col = f"{name}|s{s}"
                te[col] = abl.fit_predict(tr, te, feats, zones)
                names.append(col)
            met = evaluate(te, names, test_year)
            rows.append(met)
            x = met[met.period == "christmas"]
            print(f"s={s:2d} -> {test_year}: " + "  ".join(f"{r.method} {r.MAE:.3f}" for r in x.itertuples()),
                  flush=True)
    met = pd.concat(rows, ignore_index=True)
    met[["set", "smooth"]] = met.method.str.split("|s", n=1, expand=True, regex=False)
    met["smooth"] = met.smooth.astype(int)
    met.to_csv(os.path.join(OUT, "hsi_smoothing_metrics.csv"), index=False)

    # reproduce E3 at s = 20
    e3 = pd.read_csv(os.path.join(OUT, "ablation_metrics.csv"))
    for name in SETS:
        a = e3[e3.method == name].set_index(["year", "period"]).MAE
        b = met[(met.set == name) & (met.smooth == 20)].set_index(["year", "period"]).MAE
        assert np.allclose(a.loc[b.index], b, atol=1e-9), f"s=20 does not reproduce E3 for {name}"
    print("s = 20 reproduces E3 exactly for C and C-F")

    pd.set_option("display.width", 200)
    keep = met[met.period.isin(["christmas", "thanksgiving", "dec_other"])]
    tab = keep.pivot_table(index=["set", "period"], columns=["smooth", "year"], values="MAE")
    print("\nMAE per year\n" + tab.round(3).to_string())
    mean = keep.groupby(["set", "period", "smooth"]).MAE.mean().unstack("smooth")
    mean["max_minus_min"] = mean.max(axis=1) - mean.min(axis=1)
    print("\n3-fold mean MAE\n" + mean.round(3).to_string())
    print("\nHSI distribution on holiday rows with history\n" + pd.DataFrame(hsi_stats).round(3).to_string(index=False))
    print(f"runtime {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
