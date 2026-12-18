"""Exploratory feature analysis on training data only (plan section 3 and 4; report section 4).

Usage: python3 src/05_eda.py

Uses 2017-2019 only (the first fold's training years, never validated or tested on).
Rows: Nov-Dec model rows as in src/04_baselines.py.

Outputs in reports/:
  eda_association.csv   Spearman rho (numeric) and mutual information (all) with y,
                        on all rows and on Christmas Eve/Day rows
  eda_redundancy.csv    Spearman rho between numeric features
  eda_zone_response.csv per zone and year: Christmas Day trips / paired-day trips
  eda_h1_bias.csv       per year and day: last-week rule bias on holidays vs paired days
  fig_h1_lastweek.{png,pdf}, fig_h2_rho.{png,pdf}, fig_h3_zone_repeat.{png,pdf},
  fig_h4_retention.{png,pdf}
"""
import datetime as dt
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.feature_selection import mutual_info_regression  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from features import CAT_A, FEAT_R, build_features, model_rows  # noqa: E402
from metrics import thanksgiving  # noqa: E402

OUT = os.path.join(ROOT, "reports")
YEARS = [2017, 2018, 2019]
SEED = 42
NUM = [c for c in FEAT_R if c not in CAT_A]

# reference palette (dataviz skill, light mode); first three slots only
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 2,
    "savefig.dpi": 200, "savefig.bbox": "tight",
})


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"))
    plt.close(fig)


def paired(d):
    return [d - dt.timedelta(days=7), d - dt.timedelta(days=14)]


def main():
    os.makedirs(OUT, exist_ok=True)
    grid = pd.read_parquet(os.path.join(ROOT, "data", "processed", "grid_dev.parquet"))
    grid = grid[grid.year.isin(YEARS)]
    feat = build_features(grid)
    data = feat[model_rows(feat)].reset_index(drop=True)
    date = data.ts.dt.date
    xmas_days = {dt.date(y, 12, d) for y in YEARS for d in (24, 25)}
    is_x = date.isin(xmas_days)
    print(f"training rows 2017-2019: {len(data):,d}  (Christmas Eve/Day rows {is_x.sum():,d})")

    # ---- association with y ---------------------------------------------------
    rng = np.random.default_rng(SEED)
    samp = data.iloc[rng.choice(len(data), 60_000, replace=False)]
    mi_all = mutual_info_regression(samp[FEAT_R], samp.y, discrete_features=[c in CAT_A for c in FEAT_R],
                                    random_state=SEED)
    xs = data[is_x]
    mi_x = mutual_info_regression(xs[FEAT_R], xs.y, discrete_features=[c in CAT_A for c in FEAT_R],
                                  random_state=SEED)
    rows = []
    for i, c in enumerate(FEAT_R):
        r = {"feature": c, "type": "categorical" if c in CAT_A else "numeric",
             "MI_all": mi_all[i], "MI_christmas": mi_x[i]}
        if c not in CAT_A:
            r["rho_all"] = spearmanr(data[c], data.y)[0]
            r["rho_christmas"] = spearmanr(xs[c], xs.y)[0]
            nx = data[~is_x & data.month.eq(12)]
            r["rho_dec_other"] = spearmanr(nx[c], nx.y)[0]
        rows.append(r)
    assoc = pd.DataFrame(rows)
    assoc.to_csv(os.path.join(OUT, "eda_association.csv"), index=False)
    print("\nassociation with y (2017-2019 Nov-Dec):")
    print(assoc.round(3).to_string(index=False))

    # ---- redundancy -----------------------------------------------------------
    red = data[NUM].corr(method="spearman")
    red.to_csv(os.path.join(OUT, "eda_redundancy.csv"))
    pairs = [(a, b, red.loc[a, b]) for i, a in enumerate(NUM) for b in NUM[i + 1:] if abs(red.loc[a, b]) >= 0.9]
    print("\nnumeric pairs with |rho| >= 0.9:")
    for a, b, r in pairs:
        print(f"  {a:20s} {b:20s} {r:.3f}")

    # ---- H1: last-week rule on holidays vs paired days -------------------------
    g = grid.copy()
    g["date"] = g.ts.dt.date
    g["hour"] = g.ts.dt.hour
    tot = g.groupby(["date", "hour"]).y.sum()
    brows, curves = [], {}
    for y in YEARS:
        for name, d in [("Dec 24", dt.date(y, 12, 24)), ("Dec 25", dt.date(y, 12, 25))]:
            for kind, day in [("holiday", d)] + [("paired -7", paired(d)[0]), ("paired -14", paired(d)[1])]:
                z = g[g.date == day].set_index(["zone", "hour"]).y
                zp = g[g.date == day - dt.timedelta(days=7)].set_index(["zone", "hour"]).y
                e = zp - z
                brows.append({"year": y, "day": name, "kind": kind, "date": day.isoformat(),
                              "trips": int(z.sum()), "MAE": e.abs().mean(), "bias": e.mean(),
                              "net_over": int(e.sum()), "WAPE": 100 * e.abs().sum() / z.sum()})
            curves[(y, name)] = (tot.loc[d], tot.loc[d - dt.timedelta(days=7)])
    h1 = pd.DataFrame(brows)
    h1.to_csv(os.path.join(OUT, "eda_h1_bias.csv"), index=False)
    print("\nH1 last-week rule, Manhattan zone-hours:")
    print(h1.groupby(["day", "kind"])[["MAE", "bias", "WAPE"]].mean().round(2).to_string())

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.4), sharey=True)
    for ax, name in zip(axes, ["Dec 24", "Dec 25"]):
        act = np.mean([curves[(y, name)][0].values for y in YEARS], axis=0) / 1000
        prev = np.mean([curves[(y, name)][1].values for y in YEARS], axis=0) / 1000
        ax.plot(range(24), prev, color=ORANGE, label="Same hour last week (rule)")
        ax.plot(range(24), act, color=BLUE, label="Actual")
        ax.fill_between(range(24), act, prev, where=prev > act, color=ORANGE, alpha=0.12, linewidth=0)
        ax.set_title(name, fontsize=9, color=INK, loc="left")
        ax.set_xticks([0, 6, 12, 18, 23])
        ax.set_xlabel("Hour of day (NY local)")
    axes[0].set_ylabel("Manhattan pickups\n(thousand trips / hour)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h[::-1], l[::-1], loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=2, fontsize=8)
    save(fig, "fig_h1_lastweek")

    # ---- H2: rank association, normal December days vs Christmas ----------------
    show = ["lag2", "roll6_mean", "lag24", "lag168", "week4_mean"]
    a = assoc.set_index("feature").loc[show]
    labels = {"lag2": "y(t-2)", "roll6_mean": "Mean of last 6 h", "lag24": "y(t-24)",
              "lag168": "y(t-168)", "week4_mean": "Mean of 4 prior weeks"}
    fig, ax = plt.subplots(figsize=(4.2, 2.2))
    ypos = np.arange(len(show))[::-1]
    for yp, f in zip(ypos, show):
        ax.plot([a.rho_dec_other[f], a.rho_christmas[f]], [yp, yp], color=GRID, linewidth=2, zorder=1)
    ax.scatter(a.rho_dec_other, ypos, s=40, color=BLUE, edgecolor="white", linewidth=1.5, zorder=3,
               label="Other December days")
    ax.scatter(a.rho_christmas, ypos, s=40, color=ORANGE, edgecolor="white", linewidth=1.5, zorder=3,
               label="Dec 24-25")
    ax.set_yticks(ypos, [labels[f] for f in show])
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0.78, 1.0)
    ax.set_xlabel("Spearman ρ with y (2017-2019, zone-hours)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=8)
    save(fig, "fig_h2_rho")

    # ---- H3: do zone responses repeat across years? ------------------------------
    zday = g.groupby(["zone", "date"]).y.sum()
    zrows = []
    for y in YEARS:
        for name, d in [("Dec 24", dt.date(y, 12, 24)), ("Dec 25", dt.date(y, 12, 25)),
                        ("Thanksgiving", thanksgiving(y))]:
            h = zday.xs(d, level="date")
            p = sum(zday.xs(pd_, level="date") for pd_ in paired(d)) / 2
            zrows.append(pd.DataFrame({"year": y, "day": name, "zone": h.index, "trips": h.values,
                                       "paired_trips": p.values}))
    zr = pd.concat(zrows, ignore_index=True)
    zr["ratio"] = zr.trips / zr.paired_trips.replace(0, np.nan)
    zr.to_csv(os.path.join(OUT, "eda_zone_response.csv"), index=False)
    print("\nH3 zone response repeatability (Spearman rho of ratios between years, zones with paired >= 100 trips/day):")
    rep = []
    for name in ["Dec 24", "Dec 25", "Thanksgiving"]:
        piv = zr[zr.day == name].pivot(index="zone", columns="year", values="ratio")
        ok = zr[zr.day == name].pivot(index="zone", columns="year", values="paired_trips").min(axis=1) >= 100
        piv = piv[ok]
        for y1, y2 in [(2017, 2018), (2018, 2019), (2017, 2019)]:
            r = spearmanr(piv[y1], piv[y2])[0]
            rep.append({"day": name, "pair": f"{y1}-{y2}", "rho": r, "zones": int(ok.sum())})
        q = piv.mean(axis=1)
        print(f"  {name}: ratio range {q.min():.2f}-{q.max():.2f}, median {q.median():.2f}")
    rep = pd.DataFrame(rep)
    rep.to_csv(os.path.join(OUT, "eda_zone_repeat.csv"), index=False)
    print(rep.round(3).to_string(index=False))

    piv = zr[zr.day == "Dec 25"].pivot(index="zone", columns="year", values="ratio")
    vol = zr[zr.day == "Dec 25"].pivot(index="zone", columns="year", values="paired_trips").min(axis=1)
    piv = piv[vol >= 100]
    fig, ax = plt.subplots(figsize=(3.2, 3.0))
    ax.scatter(piv[2018], piv[2019], s=22, color=BLUE, edgecolor="white", linewidth=0.8, zorder=3)
    lim = [0, max(piv[[2018, 2019]].max()) * 1.05]
    ax.plot(lim, lim, color=INK2, linewidth=1, linestyle="--", zorder=2)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("2018: Dec 25 / paired days")
    ax.set_ylabel("2019: Dec 25 / paired days")
    r = rep[(rep.day == "Dec 25") & (rep.pair == "2018-2019")].rho.iloc[0]
    ax.text(0.04, 0.96, f"Spearman ρ = {r:.2f}\n{len(piv)} zones", transform=ax.transAxes, va="top",
            fontsize=8, color=INK)
    save(fig, "fig_h3_zone_repeat")

    # ---- H4: retention curve, Christmas vs Thanksgiving ---------------------------
    fig, ax = plt.subplots(figsize=(4.2, 2.4))
    for name, color, getd in [("Dec 25", BLUE, lambda y: dt.date(y, 12, 25)),
                              ("Thanksgiving", AQUA, thanksgiving)]:
        ratios = []
        for y in YEARS:
            d = getd(y)
            ratios.append(tot.loc[d].values / ((tot.loc[paired(d)[0]].values + tot.loc[paired(d)[1]].values) / 2))
        ax.plot(range(24), np.mean(ratios, axis=0), color=color, label=name)
    ax.axhline(1, color=INK2, linewidth=1, linestyle="--")
    ax.set_xticks([0, 6, 12, 18, 23])
    ax.set_xlabel("Hour of day (NY local)")
    ax.set_ylabel("Pickups / paired days")
    ax.legend(loc="upper right", fontsize=8)
    save(fig, "fig_h4_retention")
    print("\nThanksgiving dates:", [thanksgiving(y).isoformat() for y in YEARS])


if __name__ == "__main__":
    main()
