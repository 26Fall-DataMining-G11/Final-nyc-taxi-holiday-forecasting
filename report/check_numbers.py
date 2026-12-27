"""Check the numbers typed in body.tex against the saved result files."""
import os, re
import numpy as np, pandas as pd
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); D = R + "/data/results/"
tex = open(R + "/report/body.tex").read()
bad = 0
def chk(name, want, where=tex):
    global bad
    ok = want in where
    bad += not ok
    if not ok: print("MISSING", name, want)
sg = lambda v, n=2: ("$-$" if round(v, n) < 0 else "+") + f"{abs(v):.{n}f}"
f = pd.read_csv(D + "final/metrics.csv").set_index(["method", "period"])
dv = pd.concat([pd.read_csv(D + "dev_metrics.csv"), pd.read_csv(D + "ablation_metrics.csv")])
g = dv.groupby(["method", "period"]).MAE.agg(["mean", "std"])
rows = {"zone_mean": "Zone mean", "lag168": r"\feat{lag168} &", "lag2": r"\feat{lag2} &", "ridge_R": "Ridge, R", "lgbm_R": r"\lgr{} (12)",
        "A": "A: raw", "B": "B: top", "R+F": "R+F (21)", "C-F": "R+S (14)", "C": r"\textbf{C: R+F+S"}
main = tex[tex.index("Three folds, MAE"):tex.index(r"\label{tab:main}")]
for m, lab in rows.items():
    line = [l for l in main.split("\n") if l.startswith(lab)][0]
    cells = [re.sub(r"\\textbf\{([^}]*)\}", r"\1", c).strip(" \\") for c in line.split("&")[1:]]
    want = [f"{g.loc[(m,p),'mean']:.2f}\\sd{{{g.loc[(m,p),'std']:.2f}}}" for p in ("christmas", "dec_other", "thanksgiving")]
    c = f.loc[(m, "christmas")]
    want += [f"{c.MAE:.2f}", f"{c.WAPE:.1f}", sg(c.bias), f"{c.top14_cov:.1f}", f"{f.loc[(m,'dec_other')].MAE:.2f}", f"{f.loc[(m,'thanksgiving')].MAE:.2f}"]
    for a, b in zip(cells, want):
        if a != b: bad += 1; print("DIFF", m, a, b)
cy = pd.read_csv(D + "final/cross_year.csv").pivot(index="year", columns="period", values="pct")
for y, r in cy.iterrows():
    lab = f"{y} (test)" if y == 2025 else str(y)
    chk(f"year {y}", f"{lab} & {sg(r.christmas,1)} & {sg(r.thanksgiving,1)} & {sg(r.dec_other,1)}")
im = pd.read_csv(D + "final/importance.csv")
for k in ["daily/weekly cycle", "holiday calendar (F)", "HSI (S)"]:
    r = im[(im.kind == "group") & (im.group == k)].iloc[0]; n = 1 if r.imp_christmas > 10 else 2
    chk(k, f"{r.imp_christmas:.{n}f}"); chk(k, f"[{r.ci_lo:.{n}f}, {r.ci_hi:.{n}f}]")
for k in ["hol_block", "days_to_holiday", "is_xmas", "lag168"]:
    chk(k, f"{im[(im.kind=='feature') & (im.target==k)].imp_christmas.iloc[0]:.2f}")
s = pd.read_csv(D + "final/slices.csv"); s = s[s.period == "christmas"].set_index(["slice", "level"])
for k in [("day","day1"),("day","day2"),("block","12-18"),("volume","high")]:
    chk(str(k), f"{-s.loc[k].pct_C_R:.1f}\\%")
chk("block", f"{s.loc[('block','12-18')].MAE_R:.2f} to {s.loc[('block','12-18')].MAE_C:.2f}")
e = pd.read_csv(R + "/report/extra_checks.csv")
print(e.to_string())
ta = pd.read_parquet(R + "/data/processed/grid_with_test.parquet", columns=["year", "y"]).groupby("year").y
for y, v in ta:
    chk(f"data {y}", f"{v.sum()/1e6:.2f} & {v.mean():.1f} & {100*(v==0).mean():.1f}\\%")
N = D + "neighborhoods/"
z = pd.read_csv(N + "zones.csv").set_index("zone"); k = pd.read_csv(N + "correlations.csv"); h = pd.read_csv(N + "hours.csv")
P = ["2017-19", "2022-24", "2025"]
ch = k[(k.cuisine == "chinese") & (k.zones == "all")].set_index("period").loc[P]; it = k[(k.cuisine == "italian") & (k.zones == "all")]
chk("rho", "$\\rho=%.2f$, %.2f, %.2f" % tuple(ch.rho))
m = pd.read_csv(N + "meal_hours.csv"); po = pd.read_csv(N + "pooled.csv").set_index(["outcome", "zones"]); by = pd.read_csv(N + "by_year.csv", index_col=0).value
mx, mt = m[(m.holiday == "christmas") & (m.years == "all")].iloc[0], m[(m.holiday == "thanksgiving") & (m.years == "all")].iloc[0]
chk("meal", "it keeps %.0f\\%% of normal over seven years (91--161\\%% by year), against %.0f\\%%" % (100 * mx.chinatown, 100 * mx.median_zone)); chk("tg", "it keeps %.0f\\%%" % (100 * mt.chinatown))
rk = m[(m.holiday == "christmas") & (m.years != "all")]["rank"].tolist(); assert rk[-4:] == [1] * 4 and max(rk) == 4 and mt["rank"] == 10 and mx.median_zone < mt.median_zone
a, b = po.loc[("christmas, whole day", "all")], po.loc[("christmas, whole day", "without Chinatown")]
chk("pooled", "%.2f overall ($p=%.2f$)" % tuple(a)); chk("pooled w/o", "%.2f ($p=%.2f$) without" % tuple(b)); assert (by.filter(like="partial") > 0).all()
for zz, v in [(125, "Hudson Square kept %.0f"), (45, "Chinatown %.0f"), (42, "Central Harlem North %.0f")]: chk(str(zz), v % (100 * z.loc[zz, "kept_2017-19"]))
assert len(z) == 52
gt = pd.read_parquet(R + "/data/processed/grid_with_test.parquet"); gt["md"] = gt.ts.dt.strftime("%m-%d")
c = gt[(gt.zone == 45)].groupby(["year", "md"]).y.sum().unstack()
chk("Chinatown trips", "%d--%d trips" % (c["12-25"].min(), c["12-25"].max())); print("Chinatown 2024 Dec 18, 25:", c.loc[2024, "12-18"], c.loc[2024, "12-25"])
t = pd.read_csv(R + "/data/external/restaurants_by_tract.csv"); chk("restaurants", f"{t.restaurants.sum():,}")
sl = pd.read_csv(D + "slices_metrics.csv"); sl = sl[sl.period == "christmas"].groupby(["slice", "level"])[["MAE_R", "MAE_C"]].mean()
chk("Dec 24 folds", "%.2f to %.2f" % tuple(sl.loc[("day", "day1")])); chk("low volume folds", "%.2f to %.2f" % tuple(sl.loc[("volume", "low")]))
for v in (42, 74): assert z.loc[v, "meal_thanksgiving"] > z.loc[v, "meal_christmas"] > 1
assert z.loc[45, "meal_christmas"] > 1 > z.loc[45, "meal_thanksgiving"] and (z.meal_christmas > 1).sum() == 3
t = pd.read_csv(D + "robustness/trees.csv").query("period=='christmas'").groupby(["trees", "set"]).MAE.mean().unstack()
chk("trees", "%.1f\\%%, %.1f\\%% and %.1f\\%% with 500, 1000 and 2000" % tuple(100 * (1 - t.C / t.R)))
dv = pd.read_csv(D + "robustness/dispatch.csv", index_col=0).value
chk("surplus", "from %.0f to %.0f an hour" % (dv.over_in_top14_lgbm_R, dv.over_in_top14_C)); chk("missed", "from %.0f to %.0f." % (dv.short_in_top14_lgbm_R, dv.short_in_top14_C))
assert round(dv.overlap_top14_lgbm_R, 1) == round(dv.overlap_top14_C, 1) == 11.5
fm = pd.read_csv(D + "final/metrics.csv").pivot_table(index="method", columns="period", values="MAE"); g0 = fm.loc["lgbm_R"]
for a, k_ in [("R+S", "C-F"), ("R+F", "R+F")]:
    u, w = 100 * (1 - fm.loc[k_, "christmas"] / g0.christmas), 100 * (fm.loc[k_, "dec_other"] / g0.dec_other - 1); assert u >= 5 and w <= 2
    chk(a, (a + " gains %.1f\\%% at a cost of %.1f\\%%" if a == "R+S" else a + " %.1f\\%% at %.1f\\%%") % (u, w))
cy = pd.read_csv(D + "final/cross_year.csv"); assert (cy[cy.period != "dec_other"].diff_R_minus_C > 0).sum() == 8
mm = m[m.years != "all"].pivot(index="years", columns="holiday", values="chinatown"); assert (mm.christmas > mm.thanksgiving).all() and len(mm) == 7
mz = m[(m.years != "all") & (m.holiday == "christmas")]; chk("by year", "%.0f--%.0f\\%% by year" % (100 * mz.chinatown.min(), 100 * mz.chinatown.max())); chk("median", "(%.0f--%.0f\\%%;" % (100 * mz.median_zone.min(), 100 * mz.median_zone.max()))
print("PROBLEMS:", bad)
