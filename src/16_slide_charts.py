"""Slide figures. Reads saved data and results only; nothing is trained or scored again.
Output: slides/charts/*.png. Usage: python3 src/16_slide_charts.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import PatchCollection
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Polygon, Rectangle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "slides", "charts")
BASE, STRONG, OURS, CT = "#9c9b96", "#2a78d6", "#1baf7a", "#c4362c"  # last week, LGBM-R, ours, Chinatown
INK, MUTE, GRID = "#262624", "#6b6a66", "#e5e4e0"
plt.rcParams.update({"font.family": ["Calibri", "Carlito", "DejaVu Sans"], "font.size": 17, "axes.edgecolor": "#8a8984",
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "axes.axisbelow": True, "lines.linewidth": 2.6})


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=170, facecolor="white", bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


grid = pd.read_parquet(os.path.join(D, "processed/grid_with_test.parquet"))
grid["d"], grid["h"] = grid.ts.dt.normalize(), grid.ts.dt.hour
pred = pd.read_parquet(os.path.join(D, "results/final/predictions.parquet"))
pred["md"], pred["h"] = pred.ts.dt.strftime("%m-%d"), pred.ts.dt.hour
z = pd.read_csv(os.path.join(D, "results/neighborhoods/zones.csv")).set_index("zone")


def tday(y):
    n = pd.date_range(f"{y}-11-01", f"{y}-11-30")
    return n[n.dayofweek == 3][3]


def c01_lastweek():
    q = pred[pred.md == "12-25"].groupby("h")[["y", "lag168"]].sum() / 1000
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    ax.fill_between(q.index, q.y, q.lag168, color=BASE, alpha=0.2, lw=0)
    ax.plot(q.lag168, color=BASE); ax.plot(q.y, color=INK)
    ax.text(18, 10.9, "what last week says", ha="center", color=MUTE)
    ax.text(16.5, 2.35, "what really happened", ha="center")
    ax.text(14.6, 5.6, "cars with\nno riders", ha="center", va="center", fontsize=19, weight="bold")
    ax.set(xlabel="Hour of Dec 25, 2025", ylabel="Pickups per hour (thousand)", xlim=(0, 23), ylim=(0, 12), xticks=range(0, 24, 4))
    save(fig, "01_last_week_vs_actual")


def c02_season():
    t = grid[(grid.year == 2025) & (grid.ts >= "2025-11-01")].groupby("d").y.sum() / 1000
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(t, color=BASE)
    for d, s in [(tday(2025), "Thanksgiving"), (pd.Timestamp("2025-12-25"), "Christmas")]:
        ax.plot(d, t[d], "o", color=CT, ms=10); ax.annotate(f"{s}\n{t[d]:.0f}k", (d, t[d]), (-12, -2), textcoords="offset points", ha="right", va="center", weight="bold")
    ax.set_ylim(0, 195); ax.set_ylabel("Pickups per day (thousand)")
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %d")); ax.xaxis.set_major_locator(matplotlib.dates.DayLocator([1, 15]))
    save(fig, "02_season_2025")


def c03_dst():
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    t = grid[grid.year == 2024].groupby("ts").y.sum() / 1000
    for s, c, lab in [("2024-10-27", BASE, "a week earlier"), ("2024-11-03", CT, "clocks go back")]:
        s = pd.Timestamp(s); v = t[s:s + pd.Timedelta(hours=5)].values
        ax.bar(np.arange(6) + (-0.2 if c == BASE else 0.2), v, 0.38, color=c, label=lab)
    ax.annotate("01:00 happened twice:\ntwo real hours in one row", (1.25, 9.35), (2.2, 8.3), arrowprops=dict(arrowstyle="->", color=INK), va="center")
    ax.set(xticks=range(6), xticklabels=[f"{i:02d}:00" for i in range(6)], ylabel="Pickups (thousand)", ylim=(0, 11)); ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1, 0.66)); save(fig, "03_clock_change")


def c04_map():
    fc = json.load(open(os.path.join(D, "external/taxi_zones_manhattan.geojson")))["features"]
    cm = LinearSegmentedColormap.from_list("d", ["#1c5cab", "#86b6ef", "#f0efec", "#f0a58f", "#c4362c"])
    norm = TwoSlopeNorm(100, 20, 180)
    ids = [f["properties"]["LocationID"] for f in fc]
    fig, axs = plt.subplots(1, 2, figsize=(9, 7.6), gridspec_kw={"wspace": 0.0})
    yrs = sorted(grid.year.unique()); g = grid[grid.h.between(11, 22)].groupby(["zone", "d"]).y.sum()
    for ax, hol in zip(axs, ["Thanksgiving", "Christmas"]):
        for f in fc:
            k = f["properties"]["LocationID"]; a = c = 0
            if k in set(grid.zone):
                for y in yrs:
                    t = tday(y) if hol == "Thanksgiving" else pd.Timestamp(f"{y}-12-25")
                    a += g[k][t]; c += (g[k][t - pd.Timedelta(days=7)] + g[k][t - pd.Timedelta(days=14)]) / 2
            col = cm(norm(np.clip(100 * a / c, 20, 180))) if c / len(yrs) >= 50 else "#dcdbd7"
            geo = f["geometry"]; polys = [geo["coordinates"]] if geo["type"] == "Polygon" else geo["coordinates"]
            for p in polys:
                ax.add_patch(Polygon(np.array(p[0])[:, :2], fc=col, ec=INK if k == 45 else "white", lw=2.2 if k == 45 else 0.5, zorder=3 if k == 45 else 2))
        ax.set_xlim(-74.05, -73.905); ax.set_ylim(40.695, 40.882); ax.set_aspect(1.32); ax.axis("off")
        ax.set_title(hol, fontsize=22, weight="bold", y=0.97)
        ax.annotate(f"Chinatown\n{100 * z.loc[45, 'meal_' + hol.lower()]:.0f}%", (-73.995, 40.7145), (-73.955, 40.703), fontsize=18, weight="bold", ha="left", va="center", arrowprops=dict(arrowstyle="-", color=INK))
    cb = fig.colorbar(plt.cm.ScalarMappable(norm, cm), ax=axs, orientation="horizontal", fraction=0.035, pad=0.02, aspect=40)
    cb.set_ticks([20, 60, 100, 140, 180], labels=["20%", "60%", "100% = normal", "140%", "180%+"]); cb.outline.set_visible(False)
    save(fig, "04_map_thanksgiving_vs_christmas")


def c05_chinatown_years():
    m = pd.read_csv(os.path.join(D, "results/neighborhoods/meal_hours.csv")); m = m[m.years != "all"].pivot(index="years", columns="holiday", values="chinatown") * 100
    fig, ax = plt.subplots(figsize=(8, 4.6)); x = np.arange(len(m))
    ax.axhline(100, color=INK, lw=1.2, ls="--"); ax.text(6.55, 100, "normal\nday", ha="left", va="center", color=MUTE, fontsize=15)
    ax.vlines(x, m.thanksgiving, m.christmas, color="#d9d8d3", lw=6)
    ax.plot(x, m.christmas, "o", color=CT, ms=13, label="Christmas"); ax.plot(x, m.thanksgiving, "o", color="white", mec=MUTE, mew=2.5, ms=12, label="Thanksgiving")
    for i, v in enumerate(m.christmas): ax.text(i, v + 5, f"{v:.0f}", ha="center", va="bottom", weight="bold")
    ax.set(xticks=x, xticklabels=m.index, ylim=(50, 190), ylabel="Chinatown, 11:00–23:00\n% of normal"); ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.45, 1.0)); save(fig, "05_chinatown_seven_years")


def c06_rule():
    f = pd.read_csv(os.path.join(D, "results/final/metrics.csv")).pivot_table(index="method", columns="period", values="MAE"); r = f.loc["lgbm_R"]
    gain, cost = 100 * (1 - f.christmas / r.christmas), 100 * (f.dec_other / r.dec_other - 1)
    fig, ax = plt.subplots(figsize=(8.6, 5))
    ax.add_patch(Rectangle((-0.6, 5), 2.6, 8.5, color=OURS, alpha=0.13, lw=0)); ax.text(-0.5, 12.9, "adopt", color="#137a55", weight="bold", va="top", fontsize=20)
    ax.axhline(5, color=INK, lw=1.2, ls="--"); ax.axvline(2, color=INK, lw=1.2, ls="--")
    for k, lab, c, dx, ha in [("C", "C: calendar + HSI\n(our proposal)  2.09%", OURS, 0.18, "left"), ("C-F", "HSI only", OURS, 0.18, "left"), ("R+F", "calendar only", OURS, 0.18, "left"),
                              ("lgbm_R", "baseline", STRONG, 0.18, "left"), ("B", "B: top-12 ranking", BASE, 0, "center"), ("A", "A: raw inputs", BASE, 0, "center")]:
        ax.plot(cost[k], gain[k], "o", ms=16 if k == "C" else 12, color=c, mec=INK if k == "C" else "white", mew=2)
        ax.text(cost[k] + dx, gain[k] + (0 if ha == "left" else 0.75), lab, ha=ha, va="center" if ha == "left" else "bottom", weight="bold" if k == "C" else None, fontsize=16)
    ax.set(xlim=(-0.6, 7), ylim=(-3.2, 13.5), xlabel="Cost: error increase on ordinary December days (%)", ylabel="Benefit: Christmas\nerror reduction (%)")
    save(fig, "06_adoption_rule")


def c07_dispatch():
    d = pd.read_csv(os.path.join(D, "results/robustness/dispatch.csv"), index_col=0).value
    fig, ax = plt.subplots(figsize=(8.2, 3.6))
    for i, k in enumerate(["over", "short"]):
        for j, (m, c) in enumerate([("lgbm_R", STRONG), ("C", OURS)]):
            v = d[f"{k}_in_top14_{m}"]; yy = i + (j - 0.5) * 0.36
            ax.barh(yy, v, 0.32, color=c, label={"lgbm_R": "without holiday features", "C": "with holiday features"}[m] if i == 0 else None); ax.text(v + 2, yy, f"{v:.0f}", va="center", weight="bold")
    ax.set(yticks=[0, 1], yticklabels=["Surplus cars", "Missed riders"], ylim=(1.5, -0.5), xlim=(0, 175), xlabel="Per hour, 14 recommended zones, Dec 24–25, 2025"); ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.45, 1.0)); save(fig, "07_dispatch")


def c08_years():
    c = pd.read_csv(os.path.join(D, "results/final/cross_year.csv")).pivot(index="year", columns="period", values="pct")
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.9), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, k, t in zip(axs, ["christmas", "thanksgiving", "dec_other"], ["Christmas: 4 of 4", "Thanksgiving: 4 of 4", "Ordinary days: 1 of 4"]):
        ax.bar(range(4), c[k], 0.62, color=[OURS if v > 0 else BASE for v in c[k]]); ax.axhline(0, color=INK, lw=1.2)
        for i, v in enumerate(c[k]): ax.text(i, v + (0.8 if v > 0 else -0.8), f"{v:+.1f}", ha="center", va="bottom" if v > 0 else "top", weight="bold")
        ax.set_title(t, fontsize=19, weight="bold"); ax.set(xticks=range(4), xticklabels=["2022", "2023", "2024", "2025\ntest"], ylim=(-6, 32)); ax.grid(axis="x", visible=False)
    axs[0].set_ylabel("Error cut vs LGBM-R (%)"); save(fig, "08_wins_by_year")


def c09_penn():
    q = pred[(pred.md == "12-25") & (pred.zone == 186)].set_index("h")
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    ax.fill_between(q.index, q.C, q.y, where=q.y > q.C, color=CT, alpha=0.15, lw=0)
    ax.plot(q.y, color=INK, label="actual"); ax.plot(q.C, color=OURS, label="our forecast")
    ax.annotate(f"14:00: {q.y[14]:.0f} riders,\nwe expected {q.C[14]:.0f}", (14, q.y[14]), (3.2, 215), arrowprops=dict(arrowstyle="->", color=INK), va="center")
    ax.set(xlabel="Hour of Dec 25, 2025, Penn Station zone", ylabel="Pickups per hour", xlim=(0, 23), ylim=(0, None), xticks=range(0, 24, 4)); ax.legend(frameon=False, loc="lower right"); save(fig, "09_penn_station_miss")


def c10_repeat():
    g = grid.groupby(["year", "zone", "d"]).y.sum()
    def ratio(y):
        s = g[y].unstack(); n = (s[pd.Timestamp(f"{y}-12-11")] + s[pd.Timestamp(f"{y}-12-18")]) / 2
        return (100 * s[pd.Timestamp(f"{y}-12-25")] / n)[n >= 100]
    a, b = ratio(2018).align(ratio(2019), join="inner")
    fig, ax = plt.subplots(figsize=(6.6, 5.4))
    ax.plot([10, 115], [10, 115], color=INK, lw=1.2, ls="--")
    ax.plot(a, b, "o", ms=9, color=STRONG, mec="white", mew=1);
    ax.text(14, 106, f"rank correlation {a.corr(b, method='spearman'):.2f}, {len(a)} zones", color=MUTE)
    ax.set(xlabel="Kept on Dec 25, 2018 (% of normal)", ylabel="Kept on Dec 25, 2019 (%)", xlim=(10, 115), ylim=(10, 115)); save(fig, "10_zones_repeat")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for f in [c01_lastweek, c02_season, c03_dst, c04_map, c05_chinatown_years, c06_rule, c07_dispatch, c08_years, c09_penn, c10_repeat]:
        f()
