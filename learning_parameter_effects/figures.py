"""Export the parameter maps, controlled slices and representative trajectories."""

import argparse
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap, PowerNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, MultipleLocator
import numpy as np
import pandas as pd

from scan import ALPHAS, BLOCK, GAMMAS, HERE, SEEDS, path_for


INK = "#1f2d3d"
MUTED = "#4f6071"
GRID = "#e7ebef"
COLORS = ("#34699f", "#b94f31", "#78609a")
ALPHA_SLICES = (0.05, 0.1, 0.3)
GAMMA_SLICES = (0.1, 0.9, 0.996)
TRACE_POINTS = (
    ((0.1, 0.1), (0.05, 0.996)),
    ((0.1, 0.9), (0.3, 0.996)),
    ((0.1, 0.996), (0.5, 0.996)),
)
SETTINGS = (
    "Fixed " + r"$\theta=1,\ \delta=0.1,\ r_{\min}=4,\ r_{\max}=8,\ L=50,\ N=2500,"
    r"\ \varepsilon=0.01,\ D=0,\ c=1$"
)

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.titlecolor": INK,
    "axes.edgecolor": "#b8c2cc",
    "axes.linewidth": 0.60,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.major.width": 0.50,
    "ytick.major.width": 0.50,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "mathtext.fontset": "dejavusans",
    "axes.formatter.use_mathtext": True,
    "legend.frameon": False,
})


def heading(figure, title, subtitle=SETTINGS, *, left=0.075):
    figure.text(left, 0.978, title, fontsize=17, weight="bold", va="top")
    figure.text(left, 0.922, subtitle, fontsize=9.5, color=MUTED, va="top")


def notes(figure, lines, *, left=0.075):
    figure.text(left, 0.022, "\n".join(lines), fontsize=8.3, color=MUTED, linespacing=1.30, va="bottom")


def save(figure, axes, stem, audit):
    if audit:
        audit_dir = HERE / "figure_checks"
        audit_dir.mkdir(exist_ok=True)
        report = audit(
            figure, axes=list(np.ravel(axes)),
            json_out=audit_dir / f"{stem}.alignment.json", strict=True,
        )
        print(stem, report["verdict"], flush=True)
    figure.savefig(HERE / f"{stem}.pdf")
    figure.savefig(HERE / f"{stem}.png", dpi=300)
    plt.close(figure)


def heat_value(cells, metric):
    return cells.pivot(index="alpha", columns="gamma", values=metric).loc[list(ALPHAS), list(GAMMAS)].to_numpy()


def parameter_maps(cells, audit):
    figure = plt.figure(figsize=(13.2, 7.25), facecolor="white")
    grid = figure.add_gridspec(
        2, 5, left=0.075, right=0.951, bottom=0.180, top=0.855,
        wspace=0.10, hspace=0.22, width_ratios=[1, 0.041, 0.13, 1, 0.041],
    )
    axes = [figure.add_subplot(grid[row, col]) for row in (0, 1) for col in (0, 3)]
    color_axes = [figure.add_subplot(grid[row, col]) for row in (0, 1) for col in (1, 4)]
    mean = 100 * heat_value(cells, "cooperation_mean")
    span = 100 * heat_value(cells, "span_mean")
    drops = heat_value(cells, "drops_per_100k")
    near_periodic = heat_value(cells, "checked_periodic_seeds")
    min_cooperation = np.floor(mean.min() / 5) * 5
    max_span = max(10.0, np.ceil(span.max() / 10) * 10)
    max_drops = max(10.0, np.ceil(drops.max() / 10) * 10)
    cmap_mean = LinearSegmentedColormap.from_list("cooperation", ["#f0f3f8", "#91b4cb", "#0f527b"])
    cmap_span = LinearSegmentedColormap.from_list("span", ["#fdf7f0", "#eaa776", "#9a3926"])
    cmap_drops = LinearSegmentedColormap.from_list("drop rate", ["#fbf8ef", "#d1a85c", "#82541f"])
    cmap_count = ListedColormap(["#f0f1f5", "#cabbdc", "#9d7dbb", "#5b3c7e"])
    conditions = [
        ("a  Mean cooperation (%)", mean, cmap_mean,
         mpl.colors.Normalize(min_cooperation, 100), np.linspace(min_cooperation, 100, 5)),
        ("b  Fluctuation span (pp)", span, cmap_span,
         mpl.colors.Normalize(0, max_span), MaxNLocator(nbins=5).tick_values(0, max_span)),
        ("c  Large drops per 100,000 rounds", drops, cmap_drops,
         PowerNorm(0.65, 0, max_drops), MaxNLocator(nbins=5).tick_values(0, max_drops)),
        ("d  Seeds with near-periodic drops", near_periodic, cmap_count,
         BoundaryNorm(np.arange(-0.5, 4.5), 4), np.arange(4)),
    ]
    unverified = heat_value(cells, "stationary_seeds") < len(SEEDS)
    unverified_y, unverified_x = np.nonzero(unverified)
    for idx, (ax, cax, (title, values, cmap, norm, ticks)) in enumerate(zip(axes, color_axes, conditions)):
        mesh = ax.pcolormesh(
            np.arange(len(GAMMAS) + 1) - 0.5, np.arange(len(ALPHAS) + 1) - 0.5,
            values, cmap=cmap, norm=norm, edgecolors="white", linewidth=0.45,
        )
        ticks = ticks[(ticks >= norm.vmin) & (ticks <= norm.vmax)]
        colorbar = figure.colorbar(mesh, cax=cax, ticks=ticks, format=FuncFormatter(lambda x, _: f"{x:g}"))
        colorbar.outline.set_visible(False)
        colorbar.ax.tick_params(labelsize=8.2, length=2, pad=2)
        colorbar.ax.minorticks_off()
        if len(unverified_y):
            for color, width in (("white", 2.0), (INK, 0.85)):
                ax.scatter(unverified_x, unverified_y, marker="x", s=26, c=color, linewidths=width)
        ax.set_title(title, loc="left", fontsize=11.3, weight="bold", pad=7)
        ax.set_xticks(np.arange(len(GAMMAS)), [f"{gamma:g}" for gamma in GAMMAS],
                      fontsize=8.4, rotation=90, ha="right", va="center", rotation_mode="anchor")
        ax.set_yticks(np.arange(len(ALPHAS)), [f"{alpha:g}" for alpha in ALPHAS], fontsize=8.8)
        ax.tick_params(axis="both", which="both", length=0, pad=4)
        ax.tick_params(labelleft=idx % 2 == 0, labelbottom=idx >= 2)
        ax.set_ylim(-0.5, len(ALPHAS) - 0.5)
        for spine in ax.spines.values():
            spine.set_visible(False)
        if idx % 2 == 0:
            ax.set_ylabel("Learning rate α")
        if idx >= 2:
            ax.set_xlabel("Discount factor γ", labelpad=6)
    heading(figure, "Learning parameters shape cooperation and oscillations")
    check_text = ("× marks cells where at least one seed failed the late-window check."
                  if unverified.any() else "All runs passed the late-window check.")
    notes(figure, [
        "Three random starts per cell. Cooperation is averaged in 50-round blocks. The fluctuation span is P95 − P5 in percentage points (pp).",
        "Large drops have at least 5 pp of trough prominence and are at least 500 rounds apart. Panel d requires regular trough spacing.",
        check_text,
    ])
    save(figure, axes, "fig01_parameter_maps", audit)


def horizon(gamma):
    return -np.log10(1 - np.asarray(gamma))


def slices(cells, audit):
    figure, axes = plt.subplots(2, 2, figsize=(11.7, 7.30), facecolor="white", sharex="col", sharey="row")
    figure.subplots_adjust(left=0.09, right=0.965, bottom=0.125, top=0.780, wspace=0.19, hspace=0.30)
    metric_bounds = [
        ("cooperation_mean", "cooperation_seed_min", "cooperation_seed_max", "Mean cooperation (%)"),
        ("span_mean", "span_seed_min", "span_seed_max", "Fluctuation span (pp)"),
    ]
    for col, (varying, values, fixed) in enumerate((
        ("gamma", ALPHA_SLICES, "alpha"), ("alpha", GAMMA_SLICES, "gamma"),
    )):
        for row, (metric, low, high, label) in enumerate(metric_bounds):
            ax = axes[row, col]
            for value, color in zip(values, COLORS):
                line = cells[cells[fixed] == value].sort_values(varying)
                x = horizon(line[varying]) if varying == "gamma" else line[varying]
                ax.fill_between(x, 100 * line[low], 100 * line[high], color=color, alpha=0.15, linewidth=0)
                ax.plot(x, 100 * line[metric], color=color, marker="o", markersize=3.5, linewidth=1.35)
                unsteady = line["stationary_seeds"] < len(SEEDS)
                if unsteady.any():
                    ax.plot(np.asarray(x)[unsteady], 100 * line.loc[unsteady, metric], linestyle="none",
                            marker="x", markersize=5.0, color=INK, markeredgewidth=1.0)
            ax.set_axisbelow(True)
            ax.yaxis.grid(color=GRID, linewidth=0.7)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.set_title(f"{'abcd'[row * 2 + col]}  {label}", loc="left", fontsize=10.7, weight="bold", pad=6)
            if col == 0:
                ax.set_ylabel(label)
                gamma_ticks = [0, 0.5, 0.85, 0.95, 0.99, 0.996, 0.999]
                ax.set_xticks(horizon(gamma_ticks), [f"{value:g}" for value in gamma_ticks])
            else:
                ax.set_xscale("log")
                ax.set_xticks(ALPHAS, [f"{value:g}" for value in ALPHAS])
                ax.xaxis.set_minor_locator(FixedLocator([]))

        position = axes[0, col].get_position()
        symbol = "α" if fixed == "alpha" else "γ"
        handles = [Line2D([], [], marker="o", color=color, linewidth=1.35,
                          markersize=4, label=f"{symbol} = {value:g}")
                   for value, color in zip(values, COLORS)]
        figure.legend(handles=handles, bbox_to_anchor=(position.x0, 0.862), loc="upper left",
                      borderaxespad=0, ncols=3, handlelength=1.5, columnspacing=1.4)
    axes[1, 0].set_xlabel("Discount factor γ")
    axes[1, 1].set_xlabel("Learning rate α")
    axes[0, 0].set_ylim(top=100.5)
    axes[1, 0].set_ylim(bottom=-0.6)
    heading(figure, "Effects of changing one learning parameter", left=0.09)
    interval_text = "Lines are means and bands show the minimum and maximum across the three seeds."
    if (cells["stationary_seeds"] < len(SEEDS)).any():
        interval_text += " × marks an unresolved late-window check."
    notes(figure, [
        interval_text,
        r"Discount-factor spacing follows $-\log_{10}(1-\gamma)$. Learning rate is shown on a logarithmic scale.",
    ], left=0.09)
    save(figure, axes, "fig02_learning_slices", audit)


def trajectories(runs, audit):
    figure, axes = plt.subplots(3, 2, figsize=(12, 7.55), facecolor="white", sharex=True, sharey=True)
    figure.subplots_adjust(left=0.085, right=0.967, bottom=0.130, top=0.811, wspace=0.125, hspace=0.49)
    seed = int(SEEDS[0])
    end = min(int(runs[(runs["alpha"] == alpha) & (runs["gamma"] == gamma)]["rounds"].min())
              for row in TRACE_POINTS for alpha, gamma in row)
    start = end - 120_000
    x = np.arange(start + BLOCK, end + BLOCK, BLOCK) / 1_000_000
    minimum = 100

    for row, pairs in enumerate(TRACE_POINTS):
        for col, (alpha, gamma) in enumerate(pairs):
            ax = axes[row, col]
            record = runs[(runs["alpha"] == alpha) & (runs["gamma"] == gamma) & (runs["seed"] == seed)].iloc[0]
            with np.load(path_for(alpha, gamma), allow_pickle=False) as data:
                curve = 100 * data["trace"][0, start // BLOCK:end // BLOCK, 0]
            minimum = min(minimum, curve.min())
            ax.plot(x, curve, color=COLORS[row], linewidth=0.87)
            ax.set_axisbelow(True)
            ax.yaxis.grid(color=GRID, linewidth=0.65)
            symbol = f"γ = {gamma:g}" if col == 0 else f"α = {alpha:g}"
            if record["near_periodic"] and record["window_check"]:
                gap = record["median_gap_rounds"]
                detail = f"Median trough gap {gap/1000:.1f}k rounds"
            else:
                detail = record["regime"].capitalize()
            ax.set_title(f"{symbol}    ·    {detail}", loc="left", pad=5, fontsize=9.8, weight="medium")
            ax.set_xlim(start / 1_000_000, end / 1_000_000)
            ax.yaxis.set_major_locator(MultipleLocator(20))
            ax.xaxis.set_major_locator(MultipleLocator(0.02))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda t, _: f"{t:.2f}"))
            if col == 0:
                ax.set_ylabel("Cooperation (%)")
            if row == len(TRACE_POINTS) - 1:
                ax.set_xlabel("Round (millions)")
    axes[0, 0].set_ylim(max(0, 10 * np.floor(minimum / 10) - 1), 101.3)
    figure.text(axes[0, 0].get_position().x0, 0.865, "a  Varying γ at α = 0.1", weight="bold", fontsize=11.3)
    figure.text(axes[0, 1].get_position().x0, 0.865, "b  Varying α at γ = 0.996", weight="bold", fontsize=11.3)
    heading(figure, "Late trajectories show how cooperation drops recur", left=0.085)
    notes(figure, [
        f"One trajectory per setting (seed {seed}), plotted over the same {start:,}–{end:,} rounds.",
        "Each point represents a 50-round average. Trough gaps are estimated from the full late analysis interval.",
    ], left=0.085)
    save(figure, axes, "fig03_late_trajectories", audit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-tools", type=Path, help="Directory containing the Matplotlib alignment auditor.")
    args = parser.parse_args()
    audit = None
    if args.audit_tools:
        sys.path.insert(0, str(args.audit_tools))
        from audit_panel_alignment import require_matplotlib_panel_alignment
        audit = require_matplotlib_panel_alignment
    cells = pd.read_csv(HERE / "parameter_summary.csv")
    runs = pd.read_csv(HERE / "per_seed_results.csv")
    parameter_maps(cells, audit)
    slices(cells, audit)
    trajectories(runs, audit)


if __name__ == "__main__":
    main()
