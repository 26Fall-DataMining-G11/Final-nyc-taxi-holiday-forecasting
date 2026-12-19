"""Post-hoc checks quoted in the report; reads the frozen 2025 predictions, refits nothing."""
import importlib, os, sys
import numpy as np, pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
boot = importlib.import_module("13_final_test").paired_bootstrap

p = pd.read_parquet(os.path.join(ROOT, "data/results/final/predictions.parquet"))
dec = p[p.ts.dt.month == 12]
hol = dec.ts.dt.day.isin([24, 25])
h, o = dec[hol], dec[~hol]
rows = []
for m in ["A", "B", "R+F", "C-F"]:
    d = ((h[m] - h.y).abs() - (h.C - h.y).abs()).groupby(h.ts).mean()
    s = boot(d, 6, 10000, np.random.default_rng(42))[0]
    rows.append(("Christmas MAE, %s minus C" % m, d.mean(), *np.percentile(s, [2.5, 97.5])))
base = (o.lgbm_R - o.y).abs().mean()
for m in ["C", "R+F", "C-F"]:
    d = ((o[m] - o.y).abs() - (o.lgbm_R - o.y).abs()).groupby(o.ts.dt.date).mean().values
    s = d[np.random.default_rng(42).integers(0, len(d), (10000, len(d)))].mean(1)
    rows.append(("other-Dec cost of %s, %% of lgbm_R (day bootstrap)" % m, *(100 * np.r_[d.mean(), np.percentile(s, [2.5, 97.5])] / base)))
sw = np.where(hol, dec.C, dec.lgbm_R)
for n, v in [("lgbm_R", dec.lgbm_R), ("C", dec.C), ("switch C/lgbm_R", sw)]:
    rows.append(("whole December MAE, %s" % n, (v - dec.y).abs().mean(), np.nan, np.nan))
a = pd.read_csv(os.path.join(ROOT, "data/results/ablation_metrics.csv"))
x = a[a.period == "christmas"].pivot(index="year", columns="method", values="MAE")
t = stats.ttest_rel(x.R, x.C)
rows.append(("3-fold Christmas R minus C: mean, sd, paired t p", (x.R - x.C).mean(), (x.R - x.C).std(), t.pvalue))
out = pd.DataFrame(rows, columns=["check", "value", "lo", "hi"]).round(4)
out.to_csv(os.path.join(ROOT, "report/extra_checks.csv"), index=False)
print(out.to_string())
