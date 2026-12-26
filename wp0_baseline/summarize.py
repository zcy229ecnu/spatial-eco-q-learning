"""Summarize the WP0 runs within each regime, never across regimes, and draw the figure.

    python wp0_baseline/summarize.py

Reads reference/wp0_*_per_seed.csv and writes reference/wp0_*_summary.csv. The figure also
needs the snapshots in checkpoints/, so it is redrawn only after both runs of run.py.
"""

import argparse

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd

import regimes
from regimes import IRREGULAR, REGIMES, STATIONARY, SWITCHING, SYNCHRONOUS, WAVE, classify
from run import CACHE, POINTS, REFERENCE, SIDES

INK, MUTED = "#1f2d3d", "#4f6071"
INTERMITTENT = "intermittent"
KINDS = (STATIONARY, SYNCHRONOUS, INTERMITTENT, WAVE, SWITCHING, IRREGULAR)
COLORS = {STATIONARY: "#dfe4e9", SYNCHRONOUS: "#257de0", INTERMITTENT: "#a8cbf3", WAVE: "#f47230",
          SWITCHING: "#8a2f6b", IRREGULAR: "#97a3af"}
NAMES = {STATIONARY: "Stationary", SYNCHRONOUS: "Global, near-periodic",
         INTERMITTENT: "Global, intermittent", WAVE: "Plane or spiral wave",
         SWITCHING: "Switches between the two", IRREGULAR: "Irregular local activity"}
OSCILLATING = ((0.1, 0.996), (0.5, 0.996))


def load(name):
    return pd.read_csv(REFERENCE / f"wp0_{name}_per_seed.csv", encoding="utf-8-sig",
                       keep_default_na=True).fillna({"subtype": ""})


def summarize(runs):
    """One row per parameter cell and regime."""
    cell = ["alpha", "gamma", "side", "fixed_environment"]
    runs = runs.assign(
        is_periodic=runs["subtype"] == "periodic",
        is_plane=runs["subtype"] == "plane", is_spiral=runs["subtype"] == "spiral",
        regime=pd.Categorical(runs["regime"], REGIMES, ordered=True),
    )
    table = runs.groupby([*cell, "regime"], observed=True).agg(
        seeds=("seed", "size"),
        periodic=("is_periodic", "sum"),
        plane_waves=("is_plane", "sum"),
        spiral_waves=("is_spiral", "sum"),
        cooperation_mean=("cooperation_mean", "mean"),
        cooperation_seed_min=("cooperation_mean", "min"),
        cooperation_seed_max=("cooperation_mean", "max"),
        span_mean=("cooperation_span", "mean"),
        span_seed_min=("cooperation_span", "min"),
        span_seed_max=("cooperation_span", "max"),
        local_sd=("local_sd", "mean"),
        synchrony=("synchrony", "mean"),
        global_gap_median=("median_gap_rounds", "median"),
        global_gap_cv=("gap_cv", "median"),
        local_period_median=("local_period_rounds", "median"),
        environment_mean=("environment_mean", "mean"),
        environment_seed_min=("environment_mean", "min"),
        window_checks_passed=("window_check", "sum"),
    ).reset_index()
    # Out of step, only the local period is a cycle length. In step, the global gap is the better one.
    table.loc[table["regime"] != WAVE, "local_period_median"] = np.nan
    table.insert(5, "cell_seeds", table.groupby(cell)["seeds"].transform("sum"))
    return table


def changed_labels(runs, **thresholds):
    """Number of regimes that differ when module thresholds of regimes.py are replaced."""
    saved = {name: getattr(regimes, name) for name in thresholds}
    try:
        for name, value in thresholds.items():
            setattr(regimes, name, value)
        return sum(classify(row)[0] != row["regime"] for row in runs.to_dict("records"))
    finally:
        for name, value in saved.items():
            setattr(regimes, name, value)


def print_checks(name, runs, table):
    print(f"\n{name}: {len(runs)} trajectories")
    print(runs["regime"].value_counts().reindex(REGIMES, fill_value=0).to_string())
    assert changed_labels(runs) == 0
    for name, values in (("MIN_LOCAL_SD", (0.015, 0.025)), ("MIN_SYNCHRONY", (0.5, 0.55, 0.65, 0.7)),
                         ("MIN_RHYTHM", (0.5, 0.7)), ("MIN_SWITCH", (0.2, 0.4))):
        for value in values:
            print(f"{name} = {value}: {changed_labels(runs, **{name: value})} regimes change")
    mixed = table.groupby(["alpha", "gamma", "side", "fixed_environment"]).size() > 1
    print(f"{mixed.sum()}/{len(mixed)} cells hold more than one regime.")
    print(f"Window check failed in {(~runs['window_check']).sum()} runs. "
          f"Lowest late mean environment {runs['environment_mean'].min():.4f}.")


def kind_of(runs):
    """Regime used for colors, with intermittent synchronous runs shown apart."""
    return runs["regime"].where(runs["subtype"] != INTERMITTENT, INTERMITTENT)


def panel_title(axis, letter, text):
    axis.set_title(f"{letter}  {text}", loc="left", fontsize=10.5, weight="bold", pad=7)


def draw_map(axis, runs):
    alphas, gammas = sorted(runs["alpha"].unique()), sorted(runs["gamma"].unique())
    for (alpha, gamma), group in runs.groupby(["alpha", "gamma"]):
        row, column = alphas.index(alpha), gammas.index(gamma)
        for k, regime in enumerate(kind_of(group.sort_values("seed"))):
            axis.add_patch(Rectangle((column + 0.05 + 0.3 * k, row + 0.07), 0.3, 0.86,
                                     facecolor=COLORS[regime], edgecolor="white", linewidth=0.5))
    axis.set(xlim=(0, len(gammas)), ylim=(0, len(alphas)), xlabel=r"Discount factor $\gamma$",
             ylabel=r"Learning rate $\alpha$")
    axis.set_xticks(np.arange(len(gammas)) + 0.5, [f"{value:g}" for value in gammas], rotation=90)
    axis.set_yticks(np.arange(len(alphas)) + 0.5, [f"{value:g}" for value in alphas])
    axis.tick_params(length=0)


def draw_counts(axis, runs, point):
    selected = runs[(runs["alpha"] == point[0]) & (runs["gamma"] == point[1])]
    ticks, labels = [], []
    for k, side in enumerate(SIDES):
        for j, fixed in enumerate((False, True)):
            group = selected[(selected["side"] == side) & (selected["fixed_environment"] == fixed)]
            counts = kind_of(group).value_counts()
            place, bottom = 2.5 * k + j, 0
            for regime in KINDS:
                count = counts.get(regime, 0)
                if count:
                    axis.bar(place, count, 0.82, bottom, color=COLORS[regime], edgecolor="white", linewidth=1.2)
                    axis.text(place, bottom + count / 2, count, ha="center", va="center", fontsize=8,
                              color="white" if regime == SWITCHING else INK)
                    bottom += count
            ticks.append(place)
            labels.append("n = 1" if fixed else "n(t)")
        axis.text(2.5 * k + 0.5, -1.35, f"L = {side}", ha="center", va="top", fontsize=9, color=INK)
    axis.set_xticks(ticks, labels, fontsize=8)
    axis.set(ylim=(0, 12), yticks=(0, 4, 8, 12))
    axis.tick_params(axis="x", length=0)


def draw_spans(axis, runs, point):
    selected = runs[(runs["alpha"] == point[0]) & (runs["gamma"] == point[1]) & ~runs["fixed_environment"]]
    for k, side in enumerate(SIDES):
        group = selected[selected["side"] == side].sort_values("seed")
        shift = np.linspace(-0.28, 0.28, len(group))
        axis.scatter(k + shift, 100 * group["cooperation_span"], s=34, linewidth=0.7, edgecolor="white",
                     color=[COLORS[regime] for regime in kind_of(group)], zorder=3)
        mean = 100 * group["cooperation_span"].mean()
        axis.plot((k - 0.36, k + 0.36), (mean, mean), color=INK, linewidth=1.1, zorder=2)
    axis.set_xticks(range(len(SIDES)), [f"L = {side}" for side in SIDES])
    axis.set(ylim=(0, 48), yticks=(0, 10, 20, 30, 40))
    axis.grid(axis="y", color="#e7ebef", linewidth=0.6)
    axis.set_axisbelow(True)


def snapshots(kind, run):
    middle = f"_L{run['side']}" if kind != "scan" else ""
    path = CACHE / f"{kind}{middle}_a{run['alpha']:g}_g{run['gamma']:g}_s{run['seed']}.npz"
    with np.load(path, allow_pickle=False) as saved:
        return saved["snapshots"] / 200, int(saved["snapshot_step"])


def pick(ensemble, scan):
    """Four successive maps of one run for each structure, all with the environment evolving."""
    dynamic = ensemble[~ensemble["fixed_environment"] & (ensemble["alpha"] == 0.5)]
    synchronous = dynamic[dynamic["regime"] == SYNCHRONOUS]
    # Collapses are short, so take the seed whose stored maps come closest to a trough.
    lowest = min(synchronous.index, key=lambda index: snapshots(
        "ensemble_dynamic", synchronous.loc[index])[0].mean(axis=(1, 2)).min())
    yield "ensemble_dynamic", synchronous.loc[lowest], "Global synchrony"
    yield "scan", scan[scan["subtype"] == "plane"].iloc[0], "Plane wave"
    yield "ensemble_dynamic", dynamic[dynamic["side"] == 200].iloc[0], "Spiral waves"


def draw_snapshots(figure, spec, ensemble, scan):
    grid = spec.subgridspec(3, 5, width_ratios=(1, 1, 1, 1, 0.06), hspace=0.42, wspace=0.06)
    for row, (kind, run, title) in enumerate(pick(ensemble, scan)):
        frames, step = snapshots(kind, run)
        trough = int(frames.mean(axis=(1, 2)).argmin()) if title == "Global synchrony" else 1
        first = min(max(trough - 1, 0), len(frames) - 4)
        for column, frame in enumerate(frames[first:first + 4]):
            axis = figure.add_subplot(grid[row, column])
            image = axis.imshow(frame, vmin=0.3, vmax=1, cmap="Blues_r", interpolation="nearest")
            axis.set(xticks=[], yticks=[])
            for spine in axis.spines.values():
                spine.set_color("#d5dbe1")
                spine.set_visible(True)
            axis.set_xlabel(f"+{column * step:,} rounds", fontsize=7.5, color=MUTED, labelpad=3)
            if column == 0:
                heading = rf"{title}: $L={run['side']}$, $\alpha={run['alpha']:g}$, $\gamma={run['gamma']:g}$"
                axis.text(0, 1.06, heading, transform=axis.transAxes, fontsize=8.5, color=MUTED)
                if row == 0:
                    axis.text(0, 1.27, "b  Local cooperation at successive times",
                              transform=axis.transAxes, fontsize=10.5, weight="bold", color=INK)
    bar = figure.colorbar(image, cax=figure.add_subplot(grid[:, 4]), ticks=(0.3, 0.65, 1))
    bar.ax.tick_params(labelsize=7.5, length=0)
    bar.ax.set_title("$f_C$", fontsize=8.5)
    bar.outline.set_visible(False)


def draw(ensemble, scan):
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.5, "text.color": INK, "axes.labelcolor": INK,
        "axes.edgecolor": "#b8c2cc", "axes.linewidth": 0.6, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    figure = plt.figure(figsize=(14.4, 11.0))
    outer = figure.add_gridspec(2, 1, height_ratios=(1.55, 1), left=0.055, right=0.965, top=0.862,
                                bottom=0.062, hspace=0.36)
    upper = outer[0].subgridspec(1, 2, width_ratios=(1.35, 1), wspace=0.09)
    axis = figure.add_subplot(upper[0])
    draw_map(axis, scan)
    panel_title(axis, "a", "Regime of each of the three scan seeds, L = 50")
    draw_snapshots(figure, upper[1], ensemble, scan)
    lower = outer[1].subgridspec(1, 4, wspace=0.22)
    for k, point in enumerate(OSCILLATING):
        for offset, drawer in ((0, draw_counts), (2, draw_spans)):
            axis = figure.add_subplot(lower[k + offset])
            drawer(axis, ensemble, point)
            axis.text(0, 1.03, rf"$\alpha={point[0]:g},\ \gamma={point[1]:g}$",
                      transform=axis.transAxes, fontsize=9, color=MUTED)
            if k == 0:
                label, title = (("Seeds (of 12)", "c  Seeds in each regime, evolving n(t) and fixed n = 1")
                                if offset == 0 else
                                ("Fluctuation span (pp)", "d  Span of each seed, evolving n(t). Line: pooled mean"))
                axis.set_ylabel(label)
                axis.text(0, 1.13, title, transform=axis.transAxes, fontsize=10.5, weight="bold")
    figure.text(0.055, 0.975, "Oscillating runs are either globally synchronous or waves",
                fontsize=16, weight="bold", va="top")
    figure.legend(handles=[Patch(facecolor=COLORS[name], label=NAMES[name]) for name in KINDS],
                  loc="upper left", bbox_to_anchor=(0.048, 0.942), ncol=6, frameon=False, fontsize=9,
                  handlelength=1.1, handleheight=1.1, columnspacing=1.6)
    figure.savefig(REFERENCE / "wp0_regimes.png", dpi=170, facecolor="white")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-figure", action="store_true", help="Only rebuild the summary tables.")
    args = parser.parse_args()
    ensemble, scan = load("ensemble"), load("scan")
    assert set(zip(ensemble["alpha"], ensemble["gamma"])) == set(POINTS)
    for name, runs in (("ensemble", ensemble), ("scan", scan)):
        table = summarize(runs)
        table.to_csv(REFERENCE / f"wp0_{name}_summary.csv", index=False, encoding="utf-8-sig")
        print_checks(name, runs, table)
    if not args.no_figure:
        draw(ensemble, scan)


if __name__ == "__main__":
    main()
