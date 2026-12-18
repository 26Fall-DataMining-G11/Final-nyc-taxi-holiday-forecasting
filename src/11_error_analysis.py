"""E6 error analysis of model C on the development folds (plan section 7).

Usage: python3 src/11_error_analysis.py

Reads data/results/ablation_predictions.parquet (fixed models, no refitting) and the grid.
e = prediction - actual (positive = over-prediction). Christmas = Dec 24-25.

Outputs in reports/: err_top_cells.csv (30 largest |e| zone-hours), err_zones.csv (per zone:
error share, bias, per-year MAE), err_hours.csv (per day x hour: MAE and bias of R and C),
err_cases.csv (holiday/paired ratios for the recurring cases), err_near_days.csv
(C - R on Dec 20-28), fig_err_hours.png/.pdf, and an error_analysis.log printout.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "data", "results")
OUT = os.path.join(ROOT, "reports")
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 2,
    "savefig.dpi": 200, "savefig.bbox": "tight",
})
# (zone, day of December, hours) cases that recur in the top-error list
CASES = [(186, 25, range(12, 18), "Penn Station, Dec 25 12-18h"),
         (230, 24, range(18, 24), "Times Sq, Dec 24 18-24h"),
         (161, 24, range(18, 24), "Midtown Center, Dec 24 18-24h"),
         (142, 24, range(18, 24), "Lincoln Square East, Dec 24 18-24h"),
         (None, 24, range(18, 24), "All Manhattan, Dec 24 18-24h"),
         (None, 25, range(12, 18), "All Manhattan, Dec 25 12-18h")]


def ratio(grid, zone, day, hours, year):
    g = grid[(grid.year == year) & grid.ts.dt.hour.isin(hours)]
    if zone is not None:
        g = g[g.zone == zone]
    tot = g.groupby(g.ts.dt.normalize()).y.sum()
    d = pd.Timestamp(year, 12, day)
    paired = [tot.get(d - pd.Timedelta(days=k), np.nan) for k in (7, 14)]
    return tot.get(d, np.nan), float(np.mean(paired))


def main():
    p = pd.read_parquet(os.path.join(RES, "ablation_predictions.parquet"))
    grid = pd.read_parquet(os.path.join(ROOT, "data", "processed", "grid_dev.parquet"))
    names = pd.read_csv(os.path.join(ROOT, "data", "raw", "taxi_zone_lookup.csv")).set_index("LocationID").Zone
    p["eC"], p["eR"] = p.C - p.y, p.R - p.y
    x = p[(p.ts.dt.month == 12) & p.ts.dt.day.isin([24, 25])].copy()
    x["name"] = x.zone.map(names)
    log = []

    # 1. largest cells
    top = x.reindex(x.eC.abs().sort_values(ascending=False).index).head(30)
    top[["year", "ts", "zone", "name", "y", "R", "C", "eC"]].round({"R": 1, "C": 1, "eC": 1}).to_csv(os.path.join(OUT, "err_top_cells.csv"), index=False)
    a = x.eC.abs().sort_values(ascending=False)
    share10 = a.head(len(a) // 10).sum() / a.sum()
    worse = float(((x.eC.abs() - x.eR.abs()) > 0).mean())
    log.append(f"Christmas cells: {len(x):,d}; top 10% of cells hold {100 * share10:.1f}% of total |e|")
    log.append(f"cells where C is worse than R: {100 * worse:.1f}%")
    big = x.y >= x.y.quantile(0.9)
    log.append(f"C - R MAE on the busiest 10% of cells: {x[big].eC.abs().mean() - x[big].eR.abs().mean():+.2f}; "
               f"other cells: {x[~big].eC.abs().mean() - x[~big].eR.abs().mean():+.3f}")

    # 2. zones
    zy = x.groupby(["year", "zone"]).eC.apply(lambda e: e.abs().mean()).unstack(0)
    rho = zy.rank().corr(method="spearman")
    zs = x.groupby("zone").agg(abs_sum=("eC", lambda e: e.abs().sum()), bias=("eC", "mean"), y_mean=("y", "mean"))
    zs["share_pct"] = 100 * zs.abs_sum / zs.abs_sum.sum()
    zs["wape_pct"] = 100 * zs.abs_sum / x.groupby("zone").y.sum().clip(lower=1)
    zs = zs.join(zy.add_prefix("mae_")).sort_values("abs_sum", ascending=False)
    zs.insert(0, "name", zs.index.map(names))
    zs.round(3).to_csv(os.path.join(OUT, "err_zones.csv"))
    log.append(f"top 10 zones hold {zs.share_pct.head(10).sum():.1f}% of |e|; zone MAE rank correlation across "
               f"years: {rho.values[np.triu_indices(3, 1)].round(2).tolist()}")
    log.append("top 10 zones:\n" + zs.head(10)[["name", "share_pct", "bias", "y_mean"]].round(2).to_string())

    # 3. hours
    h = x.groupby([x.ts.dt.day.rename("day"), x.ts.dt.hour.rename("hour")]).agg(
        y=("y", "mean"), mae_R=("eR", lambda e: e.abs().mean()), mae_C=("eC", lambda e: e.abs().mean()),
        bias_R=("eR", "mean"), bias_C=("eC", "mean")).reset_index()
    h.round(3).to_csv(os.path.join(OUT, "err_hours.csv"), index=False)
    for d in (24, 25):
        s = h[h.day == d]
        lose = s[s.mae_C > s.mae_R].hour.tolist()
        log.append(f"Dec {d}: hours where C is worse than R: {lose}")

    # 4. recurring cases: holiday / paired-day ratio per year
    rows = []
    for zone, day, hours, label in CASES:
        for yr in sorted(grid.year.unique()):
            hv, nv = ratio(grid, zone, day, hours, yr)
            rows.append({"case": label, "year": yr, "dow": pd.Timestamp(yr, 12, day).day_name(),
                         "holiday": hv, "paired_mean": nv, "ratio": hv / nv})
    cases = pd.DataFrame(rows)
    cases.round(3).to_csv(os.path.join(OUT, "err_cases.csv"), index=False)
    log.append("holiday / paired-day ratio per year:\n" +
               cases.pivot(index="case", columns="year", values="ratio").round(2).to_string())
    ts = grid[(grid.zone == 230) & (grid.year == 2022) & grid.ts.dt.hour.isin(range(18, 24))]
    sat = ts.groupby(ts.ts.dt.date).y.sum()
    log.append("Times Sq 18-24h, Saturdays Oct-Dec 2022: " +
               ", ".join(f"{d:%m-%d} {sat[d]}" for d in sat.index if pd.Timestamp(d).dayofweek == 5))

    # 5. days next to Christmas
    n = p[(p.ts.dt.month == 12) & p.ts.dt.day.between(20, 28) & ~p.ts.dt.day.isin([24, 25])]
    nd = n.groupby([n.year, n.ts.dt.day.rename("day")]).apply(
        lambda g: g.eC.abs().mean() - g.eR.abs().mean(), include_groups=False).unstack(0)
    nd["mean"] = nd.mean(axis=1)
    nd.round(3).to_csv(os.path.join(OUT, "err_near_days.csv"))
    log.append("C - R MAE on days next to Christmas (per year):\n" + nd.round(2).to_string())

    # figure: MAE by hour, R vs C, Dec 24 and Dec 25
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    for ax, d in zip(axes, (24, 25)):
        s = h[h.day == d]
        ax.plot(s.hour, s.mae_R, color=BLUE, label="R (baseline)")
        ax.plot(s.hour, s.mae_C, color=ORANGE, label="C (with holiday features)")
        ax.set_title(f"Dec {d}", fontsize=9, color=INK, loc="left")
        ax.set_xlabel("Hour of day")
        ax.set_xticks(range(0, 24, 3))
    axes[0].set_ylabel("MAE (trips / zone / hour)")
    h0, l0 = axes[0].get_legend_handles_labels()
    fig.legend(h0, l0, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"fig_err_hours.{ext}"))
    plt.close(fig)

    text = "\n\n".join(log)
    print(text)
    with open(os.path.join(OUT, "error_analysis.log"), "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
