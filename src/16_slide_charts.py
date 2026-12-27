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


def c11_two_days():
    fig, axs = plt.subplots(1, 2, figsize=(15.6, 4.9), sharey=True, gridspec_kw={"wspace": 0.07})
    for ax, d, t in zip(axs, ["2025-12-11", "2025-12-25"], ["An ordinary Thursday (Dec 11)", "Christmas (Thursday, Dec 25)"]):
        q = pred[pred.ts.dt.normalize() == d]; m = (q.y - q.lag168).abs().mean(); q = q.groupby("h")[["y", "lag168"]].sum() / 1000
        ax.fill_between(q.index, q.y, q.lag168, color=CT, alpha=0.16, lw=0)
        ax.plot(q.lag168, color=BASE, lw=3, label="same hour last week"); ax.plot(q.y, color=INK, lw=3, label="what really happened")
        ax.set_title(t, fontsize=21, weight="bold"); ax.text(0.6, 12.2, f"off by {m:.0f} trips\nper zone each hour", fontsize=20, weight="bold", color=CT if m > 30 else INK, va="top")
        ax.set(xlabel="Hour of day", xlim=(0, 23), ylim=(0, 13), xticks=range(0, 24, 4))
    axs[0].set_ylabel("Pickups per hour (thousand)"); axs[0].legend(frameon=False, loc="lower right", fontsize=19); save(fig, "11_ordinary_vs_christmas")


def c12_signals():
    a = pd.read_csv(os.path.join(ROOT, "reports/eda_association.csv")).set_index("feature")
    rows = [("week4_mean", "Average of last 4 weeks"), ("lag168", "Same hour last week"), ("lag24", "Same hour yesterday"), ("lag2", "Two hours ago")]
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    for i, (k, n) in enumerate(rows):
        o, c = a.rho_dec_other[k], a.rho_christmas[k]
        ax.plot([o, c], [i, i], color="#d9d8d3", lw=7, zorder=1); ax.plot(o, i, "o", ms=14, color=BASE, zorder=2, label="ordinary December days" if i == 0 else None)
        ax.plot(c, i, "o", ms=14, color=CT, zorder=3, label="Dec 24–25" if i == 0 else None)
        ax.text(0.9885, i, f"{c - o:+.3f}", va="center", ha="left", weight="bold", fontsize=18)
    ax.set(yticks=range(4), yticklabels=[n for _, n in rows], xlim=(0.915, 0.998), ylim=(3.5, -0.5), xlabel="Rank correlation with the real count (1 = perfect)"); ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.4, 1.0)); save(fig, "12_which_signals_survive")


FC = json.load(open(os.path.join(D, "external/taxi_zones_manhattan.geojson")))["features"]
NAMES = {**z.name.to_dict(), 186: "Penn Station", 161: "Midtown Center", 162: "Midtown East", 237: "Upper East Side S", 142: "Lincoln Sq E", 163: "Midtown North", 230: "Times Square", 246: "Hudson Yards", 236: "Upper East Side N", 234: "Union Square"}
KEEP = LinearSegmentedColormap.from_list("k", ["#1c5cab", "#86b6ef", "#f0efec", "#f0a58f", "#c4362c"])


def draw_map(ax, val, cm, norm, mark=(), title=None):
    """Fill each taxi zone by val[zone]; zones without a value are grey."""
    for f in FC:
        k = f["properties"]["LocationID"]; v = val.get(k); on = v is not None and np.isfinite(v)
        geo = f["geometry"]; polys = [geo["coordinates"]] if geo["type"] == "Polygon" else geo["coordinates"]
        for p in polys:
            ax.add_patch(Polygon(np.array(p[0])[:, :2], fc=cm(norm(v)) if on else "#dcdbd7", ec=INK if k in mark else "white", lw=2 if k in mark else 0.5, zorder=3 if k in mark else 2))
    ax.set_xlim(-74.05, -73.905); ax.set_ylim(40.695, 40.882); ax.set_aspect(1.32); ax.axis("off")
    if title: ax.set_title(title, fontsize=21, weight="bold", y=0.97)


def centre(k):
    f = [f for f in FC if f["properties"]["LocationID"] == k][0]["geometry"]; c = f["coordinates"] if f["type"] == "Polygon" else max(f["coordinates"], key=lambda p: len(p[0]))
    return np.array(c[0])[:, :2].mean(axis=0)


def label(ax, k, s, xy, **kw):
    ax.annotate(s, centre(k), xy, fontsize=17, weight="bold", va="center", arrowprops=dict(arrowstyle="-", color=INK), **kw)


def bar_legend(fig, ax, norm, cm, ticks, labels, title=None):
    cb = fig.colorbar(plt.cm.ScalarMappable(norm, cm), ax=ax, orientation="horizontal", fraction=0.035, pad=0.02, aspect=32)
    cb.set_ticks(ticks, labels=labels); cb.outline.set_visible(False)
    if title: cb.set_label(title)


def c15_calendar():
    g = grid[(grid.year == 2025) & (grid.ts >= "2025-11-10")].groupby(["h", "d"]).y.sum().unstack() / 1000
    cm = LinearSegmentedColormap.from_list("s", ["#0e1b3d", "#1c5cab", "#86b6ef", "#fbe3a6", "#f4b942"]); fig, ax = plt.subplots(figsize=(10.4, 5))
    im = ax.imshow(g.values, aspect="auto", cmap=cm, vmin=0, vmax=np.nanpercentile(g.values, 99)); ax.grid(False)
    for d, n in [("2025-11-27", "Thanksgiving"), ("2025-12-25", "Christmas")]:
        i = list(g.columns).index(pd.Timestamp(d)); ax.add_patch(Rectangle((i - 0.5, -0.5), 1, 24, fill=False, ec=CT, lw=3.5, clip_on=False)); ax.text(i, -1.1, n, ha="center", weight="bold", color=CT, fontsize=19)
    t = [i for i, d in enumerate(g.columns) if d.dayofweek == 0]
    ax.set(xticks=t, xticklabels=[f"{g.columns[i]:%b} {g.columns[i].day}" for i in t], yticks=[0, 6, 12, 18, 23], ylabel="Hour of day", xlabel="One column = one day, 2025")
    cb = fig.colorbar(im, ax=ax, pad=0.015, fraction=0.03); cb.set_label("Pickups per hour (thousand)"); cb.outline.set_visible(False); save(fig, "15_calendar_heatmap")


def c16_where():
    v = grid[(grid.year == 2025) & (grid.ts >= "2025-11-01")].groupby("zone").y.mean().to_dict(); cm = LinearSegmentedColormap.from_list("s", ["#eaf3fd", "#86b6ef", "#1c5cab", "#0e1b3d"]); norm = plt.Normalize(0, 250)
    fig, ax = plt.subplots(figsize=(5.6, 7.4)); draw_map(ax, v, cm, norm, mark=(45, 186))
    label(ax, 186, "Penn Station", (-74.047, 40.775)); label(ax, 45, "Chinatown", (-73.957, 40.704)); label(ax, 42, "Harlem", (-73.99, 40.835))
    print("mean pickups", {k: round(v[k]) for k in (45, 186, 42)}, "max", max(v.values())); bar_legend(fig, ax, norm, cm, [0, 125, 250], ["0", "125", "250+"], "Average pickups per hour"); save(fig, "16_where_pickups_happen")


def c17_same_map():
    s = grid.groupby(["zone", "d"]).y.sum(); w = pd.Timedelta(days=7); norm = TwoSlopeNorm(100, 20, 180); fig, axs = plt.subplots(1, 2, figsize=(7.6, 6.8), gridspec_kw={"wspace": 0})
    for ax, y in zip(axs, (2018, 2019)):
        t = pd.Timestamp(y, 12, 25); v = {}
        for k in grid.zone.unique():
            a, b = s[k][t - w], s[k][t - 2 * w]
            if min(a, b) >= 100: v[k] = np.clip(200 * s[k][t] / (a + b), 20, 180)
        draw_map(ax, v, KEEP, norm, title=f"Christmas {y}")
    bar_legend(fig, axs, norm, KEEP, [20, 60, 100, 140, 180], ["20%", "60%", "normal", "140%", "180%+"]); save(fig, "17_same_map_two_years")


def c18_waffle():
    d = pd.read_csv(os.path.join(D, "results/robustness/dispatch.csv"), index_col=0).value; fig, axs = plt.subplots(2, 1, figsize=(9.6, 6), gridspec_kw={"hspace": 0.32})
    for ax, k, n in zip(axs, ["over", "short"], ["Empty cars", "Missed riders"]):
        a, b = int(round(d[f"{k}_in_top14_lgbm_R"])), int(round(d[f"{k}_in_top14_C"]))
        for i in range(max(a, b)):
            c = STRONG if i < min(a, b) else (OURS if b < a else CT); ax.add_patch(Rectangle((i // 5, 4 - i % 5), 0.8, 0.8, fc=c if i < min(a, b) else "white" if b < a else c, ec=c, lw=2))
        ax.set(xlim=(-0.2, 30.2), ylim=(-0.3, 5)); ax.set_aspect("equal"); ax.axis("off")
        ax.set_title(f"{n}: {a} \u2192 {b} an hour " + (f"({a - b} avoided, hollow)" if b < a else f"({b - a} more, red)"), loc="left", fontsize=21, weight="bold")
    save(fig, "18_cars_waffle")


def c19_gain_map():
    q = pred[pred.md.isin(["12-24", "12-25"])]; e = (q.lgbm_R - q.y).abs().groupby(q.zone).mean() - (q.C - q.y).abs().groupby(q.zone).mean(); print("zones better", (e > 0).sum(), "of", len(e), e.sort_values().round(1).iloc[[0, 1, -3, -2, -1]].rename(NAMES).to_dict())
    cm = LinearSegmentedColormap.from_list("g", ["#c4362c", "#f0efec", "#8fd6b4", "#137a55"]); cm = LinearSegmentedColormap.from_list("g", ["#c4362c", "#f0efec", "#137a55"]); norm = TwoSlopeNorm(0, -4, 4); fig, ax = plt.subplots(figsize=(5.4, 7.2))
    draw_map(ax, e.clip(-4, 4).to_dict(), cm, norm); bar_legend(fig, ax, norm, cm, [-4, 0, 4], ["worse by 4", "same", "better by 4"], "Trips per hour, Dec 24\u201325, 2025"); save(fig, "19_where_it_helped")


def c20_restaurants():
    cm = LinearSegmentedColormap.from_list("r", ["#fdf3e1", "#f4b942", "#c4362c"]); fig, axs = plt.subplots(1, 2, figsize=(9, 6.6), gridspec_kw={"wspace": 0.14}); a = z.chinese_share; norm = plt.Normalize(0, 30)
    draw_map(axs[0], a.clip(upper=30).to_dict(), cm, norm, mark=(45,), title="Chinese restaurants"); n2 = TwoSlopeNorm(100, 20, 180); draw_map(axs[1], (100 * z.meal_christmas).clip(20, 180).to_dict(), KEEP, n2, mark=(45,), title="Christmas demand"); print("chinese share Chinatown", a[45], a.median())
    bar_legend(fig, axs[0], norm, cm, [0, 15, 30], ["0%", "15%", "30%+ "], "Share of restaurants"); bar_legend(fig, axs[1], n2, KEEP, [60, 100, 140], ["60%", "100%", "140%"], "% of a normal day"); save(fig, "20_restaurants_vs_demand")


def c21_error_heat():
    q = pred[pred.md == "12-25"].copy(); q["e"] = q.C - q.y; top = q.groupby("zone").e.apply(lambda s: s.abs().mean()).nlargest(10).index
    m = q[q.zone.isin(top)].pivot(index="zone", columns="h", values="e").loc[top]; fig, ax = plt.subplots(figsize=(9.6, 5.4)); im = ax.imshow(m.values, aspect="auto", cmap=LinearSegmentedColormap.from_list("e", ["#c4362c", "#f7f6f3", "#1c5cab"]), vmin=-100, vmax=100); ax.grid(False)
    ax.set(xticks=range(0, 24, 3), yticks=range(10), yticklabels=[NAMES[k] for k in top], xlabel="Hour of Dec 25, 2025"); ax.tick_params(labelsize=16)
    cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.04); cb.set_ticks([-100, 0, 100], labels=["100 too\nfew", "right", "100 too\nmany"]); cb.outline.set_visible(False); save(fig, "21_error_heatmap"); print([NAMES[k] for k in top])


def c14_hours():
    tot = grid.groupby(["d", "h"]).y.sum(); fig, ax = plt.subplots(figsize=(5.8, 5.2)); w = pd.Timedelta(days=7)
    for f, c, n in [(tday, STRONG, "Thanksgiving"), (lambda y: pd.Timestamp(y, 12, 25), CT, "Christmas")]:
        v = np.mean([tot[f(y)] / ((tot[f(y) - w] + tot[f(y) - 2 * w]) / 2) for y in (2017, 2018, 2019)], axis=0) * 100
        ax.plot(range(24), v, color=c, lw=3.4, label=n); print(n, np.round(v).astype(int))
    ax.axhline(100, color=INK, lw=1.2, ls="--"); ax.text(23, 104, "normal day", ha="right", fontsize=16)
    ax.set(xlabel="Hour of day", ylabel="Pickups, % of a normal day", xlim=(0, 23), ylim=(0, 260), xticks=range(0, 24, 4)); ax.legend(frameon=False, loc="upper right"); save(fig, "14_holiday_hours")


def c13_importance():
    d = pd.read_csv(os.path.join(D, "results/final/importance.csv")); d = d[d.kind == "group"].sort_values("imp_christmas", ascending=False)
    n = {"daily/weekly cycle": "Yesterday, last week,\nlast 4 weeks", "recent volume": "The last few hours", "base calendar": "Zone, month, day, hour", "holiday calendar (F)": "Holiday calendar", "HSI (S)": "Zone holiday history"}
    fig, ax = plt.subplots(figsize=(8.6, 4.8)); y = np.arange(len(d))
    ax.barh(y, d.imp_christmas, 0.6, color=[OURS if "(" in g else STRONG for g in d.group]); ax.hlines(y, d.ci_lo, d.ci_hi, color=INK, lw=2)
    for i, (v, h) in enumerate(zip(d.imp_christmas, d.ci_hi)): ax.text(h + 0.8, i, f"+{v:.1f}", va="center", weight="bold")
    ax.set(yticks=y, yticklabels=[n[g] for g in d.group], ylim=(len(d) - 0.5, -0.5), xlim=(0, 54), xlabel="Extra error if this information is scrambled (trips)"); ax.grid(axis="y", visible=False); save(fig, "13_importance_groups")


def c02_season():
    t = grid[(grid.year == 2025) & (grid.ts >= "2025-11-01")].groupby("d").y.sum() / 1000
    fig, ax = plt.subplots(figsize=(9.4, 4.8))
    ax.plot(t, color=INK)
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
    fig, ax = plt.subplots(figsize=(8.6, 5.3))
    ax.add_patch(Rectangle((-0.6, 5), 2.6, 8.5, color=OURS, alpha=0.13, lw=0)); ax.text(-0.5, 13.1, "pass", color="#137a55", weight="bold", va="top", fontsize=20)
    ax.axhline(5, color=INK, lw=1.2, ls="--"); ax.axvline(2, color=INK, lw=1.2, ls="--")
    for k, lab, c, dx, ha in [("C", "both groups\n(our proposal): 2.09%", OURS, 0.18, "left"), ("C-F", "zone history only", OURS, 0.0, "center"), ("R+F", "calendar only", OURS, 0.0, "below"),
                              ("lgbm_R", "everyday model", STRONG, 0.18, "left"), ("B", "12 features picked\nby ranking", BASE, 0, "center"), ("A", "raw inputs", BASE, 0, "center")]:
        ax.plot(cost[k], gain[k], "o", ms=16 if k == "C" else 12, color=c, mec=INK if k == "C" else "white", mew=2)
        ax.text(max(cost[k] + dx, 0.75 if k in ("C-F", "R+F") else -9), gain[k] + {"left": 0, "center": 0.75, "below": -0.75}[ha], lab, ha="left" if ha == "left" else "center", va={"left": "center", "center": "bottom", "below": "top"}[ha], weight="bold" if k == "C" else None, fontsize=16)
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
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.7), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, k, t in zip(axs, ["christmas", "thanksgiving", "dec_other"], ["Christmas: 4 of 4", "Thanksgiving: 4 of 4", "Ordinary days: 1 of 4"]):
        ax.bar(range(4), c[k], 0.62, color=[OURS if v > 0 else BASE for v in c[k]]); ax.axhline(0, color=INK, lw=1.2)
        for i, v in enumerate(c[k]): ax.text(i, v + (0.8 if v > 0 else -0.8), f"{v:+.1f}", ha="center", va="bottom" if v > 0 else "top", weight="bold")
        ax.set_title(t, fontsize=19, weight="bold"); ax.set(xticks=range(4), xticklabels=["2022", "2023", "2024", "2025\ntest"], ylim=(-6, 32)); ax.grid(axis="x", visible=False)
    axs[0].set_ylabel("Error cut (%)"); save(fig, "08_wins_by_year")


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
    for f in [c01_lastweek, c02_season, c03_dst, c04_map, c05_chinatown_years, c06_rule, c07_dispatch, c08_years, c09_penn, c10_repeat, c11_two_days, c12_signals, c13_importance, c14_hours, c15_calendar, c16_where, c17_same_map, c18_waffle, c19_gain_map, c20_restaurants, c21_error_heat]:
        f()
