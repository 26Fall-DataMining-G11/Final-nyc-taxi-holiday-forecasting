"""One-time final evaluation on 2025 (plan sections 6-7), frozen design.

Usage:
  python3 src/13_final_test.py --dry-run   # rehearsal: train 2017-2023, test 2024 (dev data only)
  python3 src/13_final_test.py --final     # the real run: train 2017-2019 + 2022-2024, test 2025

--final refuses to run unless HEAD is the commit tagged `design-freeze`, src/ and tests/ have no
uncommitted changes, data/processed/grid_with_test.parquet exists (python3 src/02_build_grid.py
--include-test), its development years equal grid_dev.parquet exactly, and no earlier final run
left results behind. It is meant to be run once.

Everything below is fixed in FREEZE.md:
- Training years, features (A, B, R, R+F, C, C-F; B ranked on the training years), LightGBM
  and Ridge settings from data/results/final_params.json (dry run: the 2024-fold settings).
- Methods scored on identical rows: zone_mean, lag168, lag2, ridge_R, lgbm_R (= R), A, B, R+F,
  C, C-F. Strongest baseline = lgbm_R (lowest 3-fold Christmas MAE in development).
- Decision threshold: Christmas MAE of C at least 5% below lgbm_R and other-December MAE at most
  2% above it.
- Inference: hourly paired difference d_t = mean over zones of |e_base| - |e_C| on Dec 24-25;
  6-hour circular moving-block bootstrap per day, 4 blocks per day, pooled mean, 10,000
  resamples, seed 42; percentile 95% CI; two-sided p with the series centred at 0:
  p = (1 + #|mean*| >= |observed|) / 10,001. 3- and 12-hour blocks: direction only.
- Cross-year table 2022-2025 (development folds + test year), Christmas and Thanksgiving.
- E4 slices, permutation importance (1,000 resamples) and TreeSHAP, three largest C errors.

Outputs in data/results/final/ (dry run: data/results/final_dryrun/).
"""
import argparse
import importlib
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from features import FEAT_A, FEAT_C, FEAT_F, FEAT_R, FEAT_S, build_features, model_rows  # noqa: E402
from metrics import evaluate, periods  # noqa: E402

base = importlib.import_module("04_baselines")
abl = importlib.import_module("06_ablation")
slc = importlib.import_module("07_slices")
imp = importlib.import_module("08_importance")

RES = os.path.join(ROOT, "data", "results")
PROC = os.path.join(ROOT, "data", "processed")
SEED = 42
N_BOOT = 10_000
STRONGEST = "lgbm_R"
GAIN_MIN, COST_MAX = 5.0, 2.0  # percent


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def check_final_preconditions(out):
    head, tag = git("rev-parse", "HEAD"), git("rev-list", "-n", "1", "design-freeze")
    assert tag, "tag design-freeze not found"
    assert head == tag, f"HEAD {head[:12]} is not the design-freeze commit {tag[:12]}"
    dirty = git("status", "--porcelain", "--", "src", "tests")
    assert not dirty, f"uncommitted changes in src/ or tests/:\n{dirty}"
    assert not os.path.exists(os.path.join(out, "metrics.csv")), "a final run already exists; it runs once"
    return head


def paired_bootstrap(d, block, n_boot, rng):
    """d: hourly Series (both days). Returns (bootstrap means, centred bootstrap means)."""
    days = [g.values for _, g in d.groupby(d.index.date)]
    nb = 24 // block
    means = np.empty(n_boot)
    centred = np.empty(n_boot)
    cdays = [v - d.mean() for v in days]
    for b in range(n_boot):
        draws, cdraws = [], []
        for v, cv in zip(days, cdays):
            starts = rng.integers(0, len(v), nb)
            idx = (starts[:, None] + np.arange(block)[None, :]) % len(v)
            draws.append(v[idx].ravel())
            cdraws.append(cv[idx].ravel())
        means[b] = np.concatenate(draws).mean()
        centred[b] = np.concatenate(cdraws).mean()
    return means, centred


def main():
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--final", action="store_true")
    args = ap.parse_args()
    t0 = time.time()

    if args.final:
        out = os.path.join(RES, "final")
        commit = check_final_preconditions(out)
        grid = pd.read_parquet(os.path.join(PROC, "grid_with_test.parquet"))
        dev = pd.read_parquet(os.path.join(PROC, "grid_dev.parquet"))
        g_dev = grid[grid.year != 2025].sort_values(["year", "zone", "ts"]).reset_index(drop=True)
        pd.testing.assert_frame_equal(g_dev, dev.sort_values(["year", "zone", "ts"]).reset_index(drop=True))
        test_year = 2025
        with open(os.path.join(RES, "final_params.json")) as f:
            fp = json.load(f)
        ridge_alpha, lgb_params = fp["ridge"]["alpha"], fp["lgbm"]
    else:
        out = os.path.join(RES, "final_dryrun")
        commit = git("rev-parse", "HEAD")
        grid = pd.read_parquet(os.path.join(PROC, "grid_dev.parquet"))
        test_year = 2024
        cp = pd.read_csv(os.path.join(RES, "chosen_params.csv"))
        cp = cp[cp.test_year == 2024].set_index("method")
        ridge_alpha = float(cp.loc["ridge_R", "alpha"])
        lgb_params = {k: int(cp.loc["lgbm_R", k]) for k in ("num_leaves", "min_child_samples", "n_estimators")}
    os.makedirs(out, exist_ok=True)
    assert grid.year.max() == test_year
    print(f"mode {'FINAL' if args.final else 'dry run'}: test year {test_year}; commit {commit[:12]}; "
          f"ridge alpha {ridge_alpha}; lgbm {lgb_params}", flush=True)

    feat = build_features(grid)
    data = feat[model_rows(feat)].reset_index(drop=True)
    assert (data.hsi_max_src_year < data.year).all()
    zones = sorted(data.zone.unique())
    base.ZONES = zones
    tr = data[data.year < test_year]
    te = data[data.year == test_year].reset_index(drop=True)
    print(f"train rows {len(tr):,d} (years {sorted(tr.year.unique())}); test rows {len(te):,d}", flush=True)

    # ---- all methods on identical rows
    te["zone_mean"] = te.zone.map(tr.groupby("zone").y.mean())
    te["lag168"], te["lag2"] = te.lag168.astype(float), te.lag2.astype(float)
    te["ridge_R"] = base.predict(base.fit_ridge(tr, FEAT_R, ridge_alpha), "ridge", te, FEAT_R)
    abl.PARAMS = dict(lgb_params)
    b_feats, b_scores = abl.select_b(tr)
    sets = {"A": FEAT_A, "B": b_feats, "R": FEAT_R, "R+F": FEAT_R + FEAT_F, "C": FEAT_C, "C-F": FEAT_R + FEAT_S}
    for name, feats in sets.items():
        te[name] = abl.fit_predict(tr, te, feats, zones)
        print(f"  fitted {name} ({len(feats)} features)", flush=True)
    te["lgbm_R"] = te["R"]
    methods = ["zone_mean", "lag168", "lag2", "ridge_R", "lgbm_R", "A", "B", "R+F", "C", "C-F"]
    te[["year", "zone", "ts", "y"] + methods + ["hsi", "hsi_years"]].to_parquet(
        os.path.join(out, "predictions.parquet"), index=False)
    met = evaluate(te, methods, test_year)
    met.to_csv(os.path.join(out, "metrics.csv"), index=False)
    pd.DataFrame(b_scores).to_csv(os.path.join(out, "setB.csv"), index=False)

    pd.set_option("display.width", 200)
    for p in ("christmas", "thanksgiving", "dec_other"):
        print(f"\n== {p} ==\n" + met[met.period == p][["method", "MAE", "WAPE", "bias", "top14_cov",
                                                         "top14_oracle"]].round(3).to_string(index=False))

    # ---- decision threshold
    m = met.set_index(["period", "method"]).MAE
    gain = 100 * (m["christmas", STRONGEST] - m["christmas", "C"]) / m["christmas", STRONGEST]
    cost = 100 * (m["dec_other", "C"] - m["dec_other", STRONGEST]) / m["dec_other", STRONGEST]
    tgain = 100 * (m["thanksgiving", STRONGEST] - m["thanksgiving", "C"]) / m["thanksgiving", STRONGEST]
    cov = met.set_index(["period", "method"]).top14_cov
    decision = {"christmas_gain_pct": gain, "dec_other_cost_pct": cost, "thanksgiving_gain_pct": tgain,
                "meets_gain": bool(gain >= GAIN_MIN), "meets_cost": bool(cost <= COST_MAX),
                "adopt": bool(gain >= GAIN_MIN and cost <= COST_MAX),
                "top14_diff_pp": cov["christmas", "C"] - cov["christmas", STRONGEST],
                "alt_threshold_2pct": bool(gain >= 2 and cost <= COST_MAX),
                "alt_threshold_10pct": bool(gain >= 10 and cost <= COST_MAX)}

    # ---- inference on Christmas
    per = periods(test_year)
    xm = te[te.ts.dt.date.isin(per["christmas"])]
    d = (xm[STRONGEST] - xm.y).abs() - (xm.C - xm.y).abs()
    d = d.groupby(xm.ts).mean()
    assert len(d) == 48
    obs = d.mean()
    inf = {"observed_diff": obs}
    for block in (6, 3, 12):
        means, centred = paired_bootstrap(d, block, N_BOOT, np.random.default_rng(SEED))
        lo, hi = np.percentile(means, [2.5, 97.5])
        p = (1 + int((np.abs(centred) >= abs(obs)).sum())) / (N_BOOT + 1)
        inf[f"block{block}"] = {"ci_lo": lo, "ci_hi": hi, "p": p}
    print(f"\nChristmas: {STRONGEST} - C = {obs:+.3f} trips/zone/hour; 6h-block 95% CI "
          f"[{inf['block6']['ci_lo']:+.3f}, {inf['block6']['ci_hi']:+.3f}], p = {inf['block6']['p']:.4f}")
    print(f"decision: gain {gain:.2f}% (need >= {GAIN_MIN}), other-December cost {cost:+.2f}% (max {COST_MAX}) "
          f"-> {'ADOPT' if decision['adopt'] else 'do not adopt'}")

    # ---- cross-year table: development folds + this year
    dev = pd.read_csv(os.path.join(RES, "ablation_metrics.csv"))
    dev = dev[dev.year < test_year]
    rows = []
    for yr, src in [(y, dev[dev.year == y]) for y in sorted(dev.year.unique())] + [(test_year, met.replace({"lgbm_R": "R"}))]:
        mm = src.set_index(["period", "method"]).MAE
        for p in ("christmas", "thanksgiving", "dec_other"):
            rows.append({"year": yr, "period": p, "MAE_R": mm[p, "R"], "MAE_C": mm[p, "C"],
                         "diff_R_minus_C": mm[p, "R"] - mm[p, "C"],
                         "pct": 100 * (mm[p, "R"] - mm[p, "C"]) / mm[p, "R"],
                         "source": "test" if yr == test_year else "development"})
    cross = pd.DataFrame(rows)
    cross.to_csv(os.path.join(out, "cross_year.csv"), index=False)
    print("\ncross-year (positive = C better)\n" +
          cross.pivot(index="year", columns="period", values="pct").round(1).to_string())

    # ---- E4 slices
    crz = pd.read_csv(os.path.join(ROOT, "data", "crz_zones.csv"))
    sl, tiers = slc.slice_metrics(te[["year", "zone", "ts", "y", "R", "R+F", "C"]], grid, crz)
    sl.round(4).to_csv(os.path.join(out, "slices.csv"), index=False)
    tiers.round(2).to_csv(os.path.join(out, "slices_tertiles.csv"), index=False)
    s = sl[(sl.period == "christmas")][["slice", "level", "n", "MAE_R", "MAE_C", "pct_C_R"]]
    print("\nChristmas slices (pct_C_R negative = C better)\n" + s.round(2).to_string(index=False))

    # ---- three largest C errors on Christmas
    names = pd.read_csv(os.path.join(ROOT, "data", "raw", "taxi_zone_lookup.csv")).set_index("LocationID").Zone
    xc = te[te.ts.dt.date.isin(per["christmas"])].copy()
    xc["e_C"] = xc.C - xc.y
    top = xc.reindex(xc.e_C.abs().sort_values(ascending=False).index).head(3)
    top = top.assign(name=top.zone.map(names))[["ts", "zone", "name", "y", "C", "e_C", STRONGEST, "lag2",
                                                "lag168", "hsi", "hsi_years"]]
    top.to_csv(os.path.join(out, "top3_errors.csv"), index=False)
    print("\nthree largest C errors\n" + top.round({c: 2 for c in top.columns if c != "ts"}).to_string(index=False))

    # ---- permutation importance and TreeSHAP (1,000 resamples)
    mC = imp.fit(tr, zones, params=lgb_params)
    r, h, g, z = imp.fold_importance(mC, te, zones, test_year, n_boot=1000)
    ip = pd.DataFrame(r).drop(columns="imp_check")
    ip["ci_excl_0"] = (ip.ci_lo > 0) | (ip.ci_hi < 0)
    ip.to_csv(os.path.join(out, "importance.csv"), index=False)
    pd.concat(g).round(4).to_csv(os.path.join(out, "shap_groups.csv"), index=False)
    pd.concat(z).round(4).to_csv(os.path.join(out, "shap_zones.csv"), index=False)

    info = {"mode": "final" if args.final else "dry_run", "test_year": test_year, "commit": commit,
            "ridge_alpha": ridge_alpha, "lgbm": lgb_params, "setB": b_feats, "decision": decision,
            "inference": inf, "runtime_s": round(time.time() - t0, 1)}
    with open(os.path.join(out, "run_info.json"), "w") as f:
        json.dump(info, f, indent=2, default=float)
    print(json.dumps(info, indent=2, default=float))


if __name__ == "__main__":
    main()
