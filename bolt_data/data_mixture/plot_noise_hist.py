#!/usr/bin/env python3
"""
Histogram the per-config observation-noise std for each data-mixture objective.

Reads the multi-seed sample runs written by `fit_noise_std.py`
(`results/{tag}_noise_samples.csv`, 5 seeds per config) and plots one
histogram per objective of the within-config std across seeds.

Each panel overlays the sampling distribution of s that a *homoscedastic*
objective would produce at that objective's pooled sigma (s ~ sigma *
chi_{n-1} / sqrt(n-1)). Spread wider than that curve is real
config-to-config heteroscedasticity; spread matching it is just the
estimation error of a 5-seed std.

Usage (from repo root):
  python -m bolt_data.data_mixture.plot_noise_hist
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.path import Path as MPath
from matplotlib.patches import PathPatch
from scipy import stats

TAG = "qwen4b"

# objective -> (panel title, bar color); avg is the scalarization, not an objective
PANELS = [
    ("ifeval", "IFEval", "#2a78d6"),
    ("math", "MATH-500 (minerva)", "#eb6834"),
    ("code", "MBPP+ (instruct)", "#1baf7a"),
    ("avg", "avg  (scalarized objective)", "#8a8983"),
]

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
INK_3 = "#87867f"
GRID = "#e6e5e0"

BIN_W = 0.005
X_MAX = 0.08


def rounded_bar(ax, x0, width, height, color, radius_frac=0.35):
    """Bar anchored to the baseline with rounded top corners."""
    if height <= 0:
        return
    r = min(width * radius_frac, height * 0.5)
    x1 = x0 + width
    verts = [
        (x0, 0.0), (x0, height - r),
        (x0, height), (x0 + r, height),
        (x1 - r, height),
        (x1, height), (x1, height - r),
        (x1, 0.0), (x0, 0.0),
    ]
    codes = [
        MPath.MOVETO, MPath.LINETO,
        MPath.CURVE3, MPath.CURVE3,
        MPath.LINETO,
        MPath.CURVE3, MPath.CURVE3,
        MPath.LINETO, MPath.CLOSEPOLY,
    ]
    ax.add_patch(PathPatch(MPath(verts, codes), facecolor=color, edgecolor="none",
                           linewidth=0, zorder=3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", default="bolt_data/data_mixture/results")
    ap.add_argument("--tag", default=TAG)
    args = ap.parse_args()

    res_dir = Path(args.results_dir)
    df = pd.read_csv(res_dir / f"{args.tag}_noise_samples.csv")

    g = df.groupby("config_idx")
    stats_df = pd.DataFrame({"n_seeds": g.size()})
    for metric, _, _ in PANELS:
        stats_df[f"std_{metric}"] = g[metric].std(ddof=1)
    stats_df = stats_df[stats_df["n_seeds"] >= 2]

    edges = np.arange(0.0, X_MAX + BIN_W, BIN_W)
    centers = edges[:-1] + BIN_W / 2

    fig, axes = plt.subplots(
        len(PANELS), 1, figsize=(8.2, 9.0), sharex=True,
        gridspec_kw={"hspace": 0.42},
    )
    fig.patch.set_facecolor(SURFACE)

    for ax, (metric, title, color) in zip(axes, PANELS):
        s = stats_df[f"std_{metric}"].dropna().values
        n_seeds = float(stats_df["n_seeds"].mean())
        dof = stats_df["n_seeds"] - 1
        pooled = float(np.sqrt((dof * stats_df[f"std_{metric}"] ** 2).sum() / dof.sum()))

        counts, _ = np.histogram(s, bins=edges)
        # 2px surface gap between adjacent bars
        gap = BIN_W * 0.14
        for c, left in zip(counts, edges[:-1]):
            rounded_bar(ax, left + gap / 2, BIN_W - gap, float(c), color)

        # sampling distribution of s if sigma were constant at `pooled`
        xs = np.linspace(1e-4, X_MAX, 400)
        k = np.sqrt(n_seeds - 1) / pooled
        pdf = stats.chi(df=n_seeds - 1).pdf(xs * k) * k
        ax.plot(xs, pdf * len(s) * BIN_W, color=INK_2, lw=2.0, zorder=4,
                label="expected if homoscedastic")

        ax.axvline(pooled, color=INK, lw=1.5, ls=(0, (4, 3)), zorder=5,
                   label="pooled $\\sigma$")

        ax.set_facecolor(SURFACE)
        ax.set_title(title, fontsize=11.5, color=INK, loc="left", pad=8)
        ax.text(
            0.995, 0.93,
            f"pooled $\\sigma$ = {pooled:.4f}     median = {np.median(s):.4f}"
            f"     range {s.min():.4f}–{s.max():.4f}",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=9, color=INK_2,
        )
        ax.set_ylabel("configs", fontsize=9.5, color=INK_2)
        ax.set_xlim(0, X_MAX)
        ax.set_ylim(0, max(counts.max(), 1) * 1.32)
        ax.yaxis.grid(True, color=GRID, lw=0.8, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=9, colors=INK_3, length=0)
        for spine in ("top", "right", "left"):
            ax.spines[spine].set_visible(False)
        ax.spines["bottom"].set_color(GRID)

    axes[-1].set_xlabel(
        "within-config std across 5 training seeds  ($\\sigma$, accuracy units)",
        fontsize=10, color=INK_2,
    )
    handles, labels = axes[0].get_legend_handles_labels()
    leg = axes[0].legend(handles, labels, loc="upper right",
                         bbox_to_anchor=(0.995, 0.80), frameon=False,
                         fontsize=9.5, ncol=2, handlelength=1.8, columnspacing=1.6)
    for t in leg.get_texts():
        t.set_color(INK_2)

    n_seeds = int(df.groupby("config_idx").size().mode()[0])
    fig.text(0.012, 0.985, "Observation-noise spread per objective", fontsize=14,
             color=INK, ha="left", va="top")
    fig.text(0.012, 0.951,
             f"qwen4b data mixture — {len(stats_df)} configs x {n_seeds} training seeds, "
             f"shared x-axis",
             fontsize=10, color=INK_2, ha="left", va="top")
    fig.subplots_adjust(top=0.885, bottom=0.065, left=0.075, right=0.985)

    out = res_dir / f"{args.tag}_noise_std_hist.png"
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    print(f"Saved → {out}")

    # also emit the per-config stds behind the plot
    csv_out = res_dir / f"{args.tag}_noise_std_per_config.csv"
    stats_df.reset_index().to_csv(csv_out, index=False)
    print(f"Saved → {csv_out}")


if __name__ == "__main__":
    main()
