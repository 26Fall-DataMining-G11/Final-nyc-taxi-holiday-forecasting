"""Figure for permutation importance (reads data/results/importance.csv from 08_importance.py).

Usage: python3 src/09_fig_importance.py
Output: reports/fig_importance.png / .pdf
Left: feature groups shuffled together. Right: single features (3-fold mean >= 0.05, plus
the holiday-specific ones). One point per test year with its 95% block-bootstrap CI.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "reports")
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 2,
    "savefig.dpi": 200, "savefig.bbox": "tight",
})
YEARS = {2022: BLUE, 2023: ORANGE, 2024: AQUA}
ALWAYS = ["is_xmas", "is_xmas_eve", "hsi", "hsi_years"]


def panel(ax, d, order, title):
    for i, t in enumerate(order):
        for j, (y, c) in enumerate(YEARS.items()):
            r = d[(d.target == t) & (d.year == y)].iloc[0]
            yy = i + (j - 1) * 0.22
            ax.plot([r.ci_lo, r.ci_hi], [yy, yy], color=c, lw=2, solid_capstyle="round")
            ax.plot(r.imp_christmas, yy, "o", ms=5, color=c, mec="white", mew=1, label=str(y) if i == 0 else None)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([t.replace("[group] ", "") for t in order], color=INK)
    ax.invert_yaxis()
    ax.axvline(0, color=INK2, lw=0.8)
    ax.grid(axis="y", visible=False)
    ax.set_title(title, fontsize=9, color=INK, loc="left")
    ax.set_xlabel("MAE increase when shuffled (trips / zone / hour)")


def main():
    d = pd.read_csv(os.path.join(ROOT, "data", "results", "importance.csv"))
    mean = d.groupby("target").imp_christmas.mean()
    groups = mean[mean.index.str.startswith("[group]")].sort_values(ascending=False).index.tolist()
    feats = mean[~mean.index.str.startswith("[group]")]
    keep = feats[(feats >= 0.05) | feats.index.isin(ALWAYS)].sort_values(ascending=False).index.tolist()

    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 4.6), gridspec_kw={"width_ratios": [1, 1.25]})
    panel(a, d, groups, "Feature groups (shuffled together)")
    panel(b, d, keep, "Single features")
    h, lab = a.get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=8,
               title="Test year (point = importance, line = 95% CI)", title_fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"fig_importance.{ext}"))
    plt.close(fig)


if __name__ == "__main__":
    main()
