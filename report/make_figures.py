"""Figures for the report. Usage: python3 report/make_figures.py (reads saved results only).

fig_eda: training years 2017-2019 only. fig_importance: the one-time 2025 test run.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "report", "figures")
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 7.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.5, "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 1.6,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def fig_eda():
    g = pd.read_parquet(os.path.join(ROOT, "data/processed/grid_dev.parquet"))
    g = g[g.year <= 2019].sort_values(["year", "zone", "ts"])
    g["last"] = g.groupby(["year", "zone"]).y.shift(168)
    d = g[(g.ts.dt.month == 12) & (g.ts.dt.day == 25)]
    h = d.groupby(d.ts.dt.hour)[["y", "last"]].mean()
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(6.9, 1.85), gridspec_kw={"width_ratios": [1.1, 1, 1], "wspace": 0.62})
    a.plot(h.index, h["last"], color=ORANGE, label="same hour last week")
    a.plot(h.index, h.y, color=BLUE, label="actual")
    a.set_xlabel("hour of Dec 25")
    a.set_ylabel("pickups / zone / hour")
    a.set_xticks(range(0, 24, 6))
    a.set_ylim(0, h.values.max() * 1.45)
    a.legend(loc="upper left", fontsize=6.8, handlelength=1.4)
    a.set_title("(a) Last week over-predicts", fontsize=7.8, loc="left", color=INK)

    s = pd.read_csv(os.path.join(ROOT, "reports/eda_association.csv"))
    rows = [("lag2", "lag 2"), ("lag24", "lag 24"), ("lag168", "lag 168"), ("week4_mean", "4-week mean")]
    f = s.set_index(s.columns[0])
    cd = [x for x in s.columns if "other" in x.lower()][0]
    cx = [x for x in s.columns if "rho" in x.lower() and ("xmas" in x.lower() or "christmas" in x.lower())][0]
    for i, (k, lab) in enumerate(rows):
        b.plot([f.loc[k, cd], f.loc[k, cx]], [i, i], color=GRID, lw=2.5, zorder=1)
        b.plot(f.loc[k, cd], i, "o", color=ORANGE, ms=4.5, label="other Dec" if i == 0 else None)
        b.plot(f.loc[k, cx], i, "o", color=BLUE, ms=4.5, label="Dec 24-25" if i == 0 else None)
    b.set_yticks(range(len(rows)), [r[1] for r in rows], color=INK)
    b.set_ylim(len(rows) - 0.4, -1.35); b.set_xticks([0.92, 0.95, 0.98])
    b.set_xlim(0.905, 0.99)
    b.set_xlabel(r"Spearman $\rho$ with target")
    b.legend(loc="upper right", ncol=2, fontsize=6.4, columnspacing=0.6, handletextpad=0.1, borderaxespad=0)
    b.set_title("(b) Weekly features weaken", fontsize=7.8, loc="left", color=INK)

    z = pd.read_csv(os.path.join(ROOT, "reports/eda_zone_response.csv"))
    z = z[z.day == "Dec 25"]
    ok = z.groupby("zone").paired_trips.min() >= 100
    z = z[z.zone.map(ok)].pivot(index="zone", columns="year", values="ratio").dropna()
    rho = z.corr(method="spearman").loc[2018, 2019]
    print("H3 zones", len(z), "rho 2018-2019", round(rho, 3))
    c.plot([0.1, 1.1], [0.1, 1.1], color=INK2, lw=0.7, ls="--")
    c.plot(z[2018], z[2019], "o", ms=3.2, color=BLUE, mec="white", mew=0.4)
    c.set_xlabel("Dec 25 / normal, 2018")
    c.set_ylabel("Dec 25 / normal, 2019")
    c.set_title("(c) Zone response repeats", fontsize=7.8, loc="left", color=INK)
    c.set_xlim(0.1, 1.15); c.set_ylim(0.1, 1.15)
    fig.savefig(os.path.join(OUT, "fig_eda.pdf"))
    fig.savefig(os.path.join(OUT, "fig_eda.png"), dpi=200)


def fig_importance():
    d = pd.read_csv(os.path.join(ROOT, "data/results/final/importance.csv"))
    gr = d[d.kind == "group"].sort_values("imp_christmas", ascending=False)
    ft = d[d.kind == "feature"].sort_values("imp_christmas", ascending=False)
    names = {"base calendar": "Base calendar", "recent volume": "Recent volume", "daily/weekly cycle": "Daily/weekly cycle",
             "holiday calendar (F)": "Holiday calendar F", "HSI (S)": "HSI S"}
    rows = [(names[r.group], r) for r in gr.itertuples()] + [(None, None)] + [(r.target, r) for r in ft.itertuples()]
    fig, ax = plt.subplots(figsize=(3.15, 4.1))
    ticks, labs = [], []
    for i, (n, r) in enumerate(rows):
        if r is None:
            ax.axhline(i, color=INK2, lw=0.6)
            continue
        col = ORANGE if r.group in ("holiday calendar (F)", "HSI (S)") else BLUE
        sig = r.ci_lo > 0 or r.ci_hi < 0
        ax.plot([r.ci_lo, r.ci_hi], [i, i], color=col, lw=1.3)
        ax.plot(r.imp_christmas, i, "o", ms=3.6, color=col, mfc=col if sig else "white", mew=0.9)
        ticks.append(i); labs.append(n)
    ax.set_xscale("symlog", linthresh=0.1, linscale=0.6)
    ax.set_xticks([0, 0.1, 1, 10], ["0", "0.1", "1", "10"])
    ax.set_xlim(-0.12, 60)
    ax.axvline(0, color=INK2, lw=0.7)
    ax.set_yticks(ticks, labs, fontsize=6.4, color=INK)
    ax.set_ylim(len(rows) - 0.4, -0.6)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("MAE increase when shuffled (trips/zone/hour)")
    h = [plt.Line2D([], [], color=BLUE, marker="o", ms=3.6, lw=1.3), plt.Line2D([], [], color=ORANGE, marker="o", ms=3.6, lw=1.3)]
    ax.legend(h, ["set R", "F and HSI"], loc="lower right", fontsize=6.8)
    fig.savefig(os.path.join(OUT, "fig_importance.pdf"))
    fig.savefig(os.path.join(OUT, "fig_importance.png"), dpi=200)


if __name__ == "__main__":
    fig_eda()
    fig_importance()
