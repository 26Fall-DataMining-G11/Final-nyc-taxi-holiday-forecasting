"""Parameter selection for the final model (plan section 6, last fold), development data only.

Usage: python3 src/12_final_tuning.py

Final fold: train 2017-2019 + 2022-2024, test 2025. As in every development fold, parameters
are chosen on the last training year: fit on 2017-2019 + 2022-2023, validate on 2024 Nov-Dec
(all zone-hours), same 18-config LightGBM grid and 4 Ridge alphas, same tie rule.
The chosen LightGBM setting is then used for every feature set in the final run.

Output: data/results/final_params.json, final_tuning.csv
"""
import importlib
import json
import os
import sys
import time

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from features import FEAT_R, build_features, model_rows  # noqa: E402

base = importlib.import_module("04_baselines")
OUT = os.path.join(ROOT, "data", "results")
DEV_YEARS = [2017, 2018, 2019, 2022, 2023, 2024]


def main():
    t0 = time.time()
    grid = pd.read_parquet(os.path.join(ROOT, "data", "processed", "grid_dev.parquet"))
    assert set(grid.year.unique()) == set(DEV_YEARS), "grid must contain development years only"
    feat = build_features(grid)
    data = feat[model_rows(feat)].reset_index(drop=True)
    base.ZONES = sorted(data.zone.unique())

    a, res_r = base.tune(data, DEV_YEARS, "ridge", FEAT_R, [{"alpha": x} for x in base.RIDGE_ALPHAS])
    p, res_l = base.tune(data, DEV_YEARS, "lgb", FEAT_R, base.LGB_GRID)
    pd.concat([res_r, res_l]).to_csv(os.path.join(OUT, "final_tuning.csv"), index=False)
    out = {"train_years": DEV_YEARS, "inner_fit_years": DEV_YEARS[:-1], "inner_val_year": DEV_YEARS[-1],
           "ridge": a, "lgbm": p, "learning_rate": 0.05, "objective": "l1", "seed": base.SEED,
           "runtime_s": round(time.time() - t0, 1)}
    with open(os.path.join(OUT, "final_params.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
