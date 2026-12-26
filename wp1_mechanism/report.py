"""Summarize the WP1 runs, compare them with the drift balance and draw the figure.

    python wp1_mechanism/report.py

Reads reference/wp1_*.csv and writes reference/wp1_*_summary.csv. The figure also needs the
aligned Q values in checkpoints/, so experiments.py cycle must have been run on this machine.
"""

import argparse

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from interventions import COST, GAIN, R_MAX
from experiments import CACHE, COLLAPSED, P_POINTS, PATCH_POINTS, PATCH_SIZES, REFERENCE

INK, MUTED, RULE = "#1f2d3d", "#4f6071", "#e7ebef"
COOPERATE, DEFECT = "#257de0", "#e0631f"
ALPHA_COLORS = {0.1: "#6da7ec", 0.2: "#2a78d6", 0.5: "#0d366b"}
BLUES = LinearSegmentedColormap.from_list("blues", ("#f7f9fb", "#86b6ef", "#2a78d6", "#0d366b"))
# Below this fraction of active tiles a run counts as quiet.
QUIET = 0.01


def balance(value):
    """Coefficients of the balance below, as a quadratic a f^2 + b f + c = GAIN p / (1 - p).

    While a neighborhood collapses, Q_C and Q_D stay equal and fall together. Everyone near the
    site cooperates with rate f, so cooperation pays P_C = R_MAX (1 + 4 f) / 5 - COST and
    defection P_D = 4 R_MAX f / 5. Let v = (1 - gamma) max Q. A chosen action's value changes by
    alpha (P - v), the other one changes with probability p, and the gap is constant when

        f (v - P_C) - (1 - f) (v - P_D) = GAIN p / (1 - p).
    """
    slope = 0.8 * R_MAX
    base = R_MAX / 5 - COST
    return -2 * slope, 2 * value - base + slope, -value


def collapse_cooperation(p, value=R_MAX - COST):
    """Cooperation rate of a uniform collapse starting from full cooperation, or nan without one."""
    a, b, c = balance(value)
    root = b * b - 4 * a * (c - GAIN * p / (1 - p))
    return (-b + np.sqrt(root)) / (2 * a) if root >= 0 else np.nan


def critical_probability(value=R_MAX - COST):
    """Largest p for which the balance has a solution."""
    a, b, c = balance(value)
    peak = (c - b * b / (4 * a)) / GAIN
    return peak / (1 + peak)


def load(name):
    return pd.read_csv(REFERENCE / f"wp1_{name}.csv", encoding="utf-8-sig")


def summarize_counterfactual(runs):
    table = runs.groupby(["alpha", "gamma", "start", "p"]).agg(
        seeds=("seed", "size"),
        active_seeds=("active_fraction", lambda values: (values >= QUIET).sum()),
        collapsed_fraction=("collapsed_fraction", "mean"),
        collapsed_seed_min=("collapsed_fraction", "min"),
        collapsed_seed_max=("collapsed_fraction", "max"),
        collapsed_first_half=("collapsed_first_half", "mean"),
        collapsed_second_half=("collapsed_second_half", "mean"),
        active_fraction=("active_fraction", "mean"),
        active_seed_min=("active_fraction", "min"),
        active_seed_max=("active_fraction", "max"),
        cooperation_mean=("cooperation_mean", "mean"),
        rest_median=("rest_median", "median"),
        gap_median=("gap_median", "median"),
    ).reset_index()
    return table


def summarize_trough(runs):
    """Runs from full cooperation that never collapsed are counted, not averaged in."""
    runs = runs.assign(collapsed=runs["trough"] < 0.9)
    table = runs.groupby(["alpha", "gamma", "p"]).agg(
        seeds=("seed", "size"), collapsed_seeds=("collapsed", "sum"),
    ).reset_index()
    kept = runs[runs["collapsed"]].groupby(["alpha", "gamma", "p"])["trough"].agg(
        trough_median="median", trough_min="min", trough_max="max").reset_index()
    table = table.merge(kept, how="left")
    table["predicted"] = [collapse_cooperation(p) for p in table["p"]]
    return table


def summarize_patch(runs):
    """Branches whose control collapsed by itself are left out of the propagation rate."""
    cell = ["alpha", "delay", "hold", "size"]
    table = runs.groupby(cell).agg(
        branches=("control_calm", "size"), calm=("control_calm", "sum")).reset_index()
    calm = runs[runs["control_calm"]]
    kept = calm.groupby(cell).agg(
        seeds=("seed", "nunique"), propagated=("propagated", "sum"),
        gap_median=("gap_median", "median")).reset_index()
    table = table.merge(kept, how="left")
    table["propagation_rate"] = table["propagated"] / table["calm"]
    return table


def critical_sizes(table):
    """Smallest size that propagates in at least half of the calm branches."""
    for keys, group in table.groupby(["alpha", "delay", "hold"]):
        above = group.loc[group["propagation_rate"] >= 0.5, "size"]
        yield *keys, group["gap_median"].iloc[0], group["calm"].max(), above.min() if len(above) else np.nan


def panel(axis, letter, title, note=""):
    axis.text(0, 1.115, f"{letter}  {title}", transform=axis.transAxes, fontsize=10.5, weight="bold", color=INK)
    axis.text(0, 1.035, note, transform=axis.transAxes, fontsize=8.5, color=MUTED)


def draw_gap(axis, figure):
    with np.load(CACHE / "cycle_a0.5_g0.996_s2027.npz") as saved:
        image = axis.imshow(saved["gap"], cmap=BLUES, vmin=0, vmax=120, interpolation="nearest")
        axis.contour(saved["cooperation"], levels=[COLLAPSED], colors=DEFECT, linewidths=1.3)
    axis.set(xticks=[], yticks=[])
    bar = figure.colorbar(image, ax=axis, fraction=0.046, pad=0.03, ticks=(0, 60, 120), extend="both")
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=8)
    panel(axis, "a", r"Value gap $Q_C-Q_D$ of every site",
          r"$\alpha=0.5,\ \gamma=0.996,\ L=100$. Orange: edge of the collapsed region")


def draw_cycle(axis):
    files = sorted(CACHE.glob("cycle_a0.5_g0.996_s*.npz"))
    lines, weights = [], []
    for path in files:
        with np.load(path) as saved:
            lines.append(saved["aligned"])
            weights.append(int(saved["count"]))
            time = (np.arange(saved["aligned"].shape[1]) - int(saved["before"])) * int(saved["step"])
    cooperate, defect, _ = np.average(lines, axis=0, weights=weights)
    keep = (time >= -600) & (time <= 1500)
    axis.fill_between(time[keep], defect[keep], cooperate[keep], color="#dbe8f8", linewidth=0)
    axis.plot(time[keep], cooperate[keep], color=COOPERATE, linewidth=2)
    axis.plot(time[keep], defect[keep], color=DEFECT, linewidth=2)
    axis.axvline(0, color=MUTED, linewidth=0.8, linestyle=(0, (3, 3)))
    axis.text(740, 1625, "$Q_C$", ha="right", fontsize=10)
    axis.text(1010, 1535, "$Q_D$", ha="left", fontsize=10)
    axis.text(18, 1737, "front arrives", fontsize=8, color=MUTED, va="top")
    axis.text(-25, 1540, "both fall\ntogether", fontsize=8, color=MUTED, ha="right", va="center")
    axis.text(980, 1597, "gap reopens", fontsize=8, color=MUTED, ha="center", va="center")
    axis.set(xlabel="Rounds from local collapse", ylabel="Mean Q value", xlim=(-600, 1500), ylim=(1440, 1740))
    axis.grid(axis="y", color=RULE, linewidth=0.6)
    panel(axis, "b", "Both values around a passing front", f"Mean of {sum(weights):,} local collapses, 4 seeds")


def draw_activity(axis, table):
    table = table[table["start"] == "random"]
    for alpha, gamma in P_POINTS:
        rows = table[(table["alpha"] == alpha) & (table["gamma"] == gamma)]
        x = rows["p"].replace(0, 4e-4)
        style = dict(color=ALPHA_COLORS[alpha], linestyle=(0, (3, 1.5)) if gamma == 0.99 else "-")
        axis.plot(x[1:], 100 * rows["collapsed_fraction"][1:], linewidth=1.8, **style)
        axis.scatter(x, 100 * rows["collapsed_fraction"], s=26, color=ALPHA_COLORS[alpha],
                     edgecolor="white", linewidth=0.7, zorder=3)
    axis.set_xscale("log")
    axis.set_xticks((4e-4, 1e-3, 1e-2, 1e-1, 1), ("0", "0.001", "0.01", "0.1", "1"))
    axis.minorticks_off()
    axis.set(xlabel="Probability $p$ of a counterfactual update", ylabel="Collapsed area (%)", ylim=(-1.5, None))
    axis.grid(axis="y", color=RULE, linewidth=0.6)
    axis.legend(handles=[Line2D([], [], color=ALPHA_COLORS[a], linewidth=2,
                                linestyle=(0, (3, 1.5)) if g == 0.99 else "-",
                                label=rf"$\alpha={a:g},\ \gamma={g:g}$") for a, g in P_POINTS],
                frameon=False, fontsize=8, loc="lower left", handlelength=2.2)
    panel(axis, "c", "Few extra updates widen the collapse", "Random starts, L = 100, mean of 4 seeds")


def draw_trough(axis, table):
    limit = critical_probability()
    grid = np.linspace(0, limit, 400)[:-1]
    axis.plot(grid, [100 * collapse_cooperation(p) for p in grid], color=INK, linewidth=1.6)
    axis.axvline(limit, color=MUTED, linewidth=0.8, linestyle=(0, (3, 3)))
    axis.text(limit + 0.012, 53.3, f"no solution beyond\n$p$ = {limit:.2f}", fontsize=8, color=MUTED, va="bottom")
    for alpha, marker in ((0.5, "o"), (0.2, "s"), (0.1, "^")):
        rows = table[(table["alpha"] == alpha) & (table["collapsed_seeds"] > 0)]
        axis.scatter(rows["p"], 100 * rows["trough_median"], s=38, marker=marker, color=ALPHA_COLORS[alpha],
                     edgecolor="white", linewidth=0.8, zorder=3, label=rf"$\alpha={alpha:g}$")
    axis.plot([], [], color=INK, linewidth=1.6, label="Drift balance, no fit")
    axis.set(xlabel="Probability $p$ of a counterfactual update", ylabel="Lowest cooperation (%)",
             xlim=(-0.02, 0.72), ylim=(52, 84))
    axis.grid(axis="y", color=RULE, linewidth=0.6)
    axis.legend(frameon=False, fontsize=8, loc="upper left")
    panel(axis, "d", "Depth of the global collapse", r"$\gamma=0.996$, L = 50, median of the seeds that collapsed")


def draw_rates(axis, table, column, labels):
    rates = table.pivot(index="size", columns=column, values="propagation_rate").reindex(PATCH_SIZES)
    axis.imshow(100 * rates, cmap=BLUES, vmin=0, vmax=100, aspect="auto", origin="lower")
    for (row, col), rate in np.ndenumerate(rates.to_numpy()):
        axis.text(col, row, f"{100 * rate:.0f}", ha="center", va="center", fontsize=8.5,
                  color="white" if rate > 0.55 else INK)
    axis.set_xticks(range(len(rates.columns)), labels(rates.columns))
    axis.set_yticks(range(len(PATCH_SIZES)), [f"{size}×{size}" for size in PATCH_SIZES])
    axis.set_xticks(np.arange(len(rates.columns) + 1) - 0.5, minor=True)
    axis.set_yticks(np.arange(len(PATCH_SIZES) + 1) - 0.5, minor=True)
    axis.grid(which="minor", color="white", linewidth=2)
    axis.tick_params(which="both", length=0)
    axis.spines[:].set_visible(False)
    axis.set_ylabel("Patch size")


def draw(tables):
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.5, "text.color": INK, "axes.labelcolor": INK,
        "axes.edgecolor": "#b8c2cc", "axes.linewidth": 0.6, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    figure, axes = plt.subplots(2, 3, figsize=(15.2, 9.6))
    figure.subplots_adjust(left=0.05, right=0.985, top=0.855, bottom=0.075, wspace=0.24, hspace=0.42)
    draw_gap(axes[0, 0], figure)
    draw_cycle(axes[0, 1])
    draw_activity(axes[0, 2], tables["counterfactual"])
    draw_trough(axes[1, 0], tables["trough"])
    plan, cells = PATCH_POINTS[0.5], tables["patch"][tables["patch"]["alpha"] == 0.5]
    by_delay = cells[cells["hold"] == plan["hold"]]
    gaps = by_delay.groupby("delay")["gap_median"].median()
    draw_rates(axes[1, 1], by_delay, "delay", lambda values: [f"{v:,}\n{gaps[v]:.0f}" for v in values])
    axes[1, 1].set_xlabel("Rounds since recovery  /  median $Q_C-Q_D$")
    panel(axes[1, 1], "e", "Planted patches that spread (%)", rf"$\alpha=0.5$, L = 50, patch held for {plan['hold']} rounds")
    draw_rates(axes[1, 2], cells[cells["delay"] == plan["delay"]], "hold", lambda values: [f"{v}" for v in values])
    axes[1, 2].set_xlabel("Rounds the patch is held")
    panel(axes[1, 2], "f", "Size and hold time trade off (%)", rf"$\alpha=0.5$, planted {plan['delay']:,} rounds after recovery")
    figure.text(0.05, 0.972, "A stale $Q_D$ makes cooperation excitable, then refractory", fontsize=16, weight="bold", va="top")
    figure.savefig(REFERENCE / "wp1_mechanism.png", dpi=170, facecolor="white")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-figure", action="store_true", help="Only rebuild the summary tables.")
    args = parser.parse_args()
    tables = dict(counterfactual=summarize_counterfactual(load("counterfactual")),
                  trough=summarize_trough(load("trough")), patch=summarize_patch(load("patch")))
    for name, table in tables.items():
        table.to_csv(REFERENCE / f"wp1_{name}_summary.csv", index=False, encoding="utf-8-sig")
        print(f"\n{name}\n{table.round(4).to_string(index=False)}")
    print("\nSmallest patch that spreads in half of the calm branches: "
          "alpha, delay, hold, median gap, branches, size")
    for row in critical_sizes(tables["patch"]):
        print(*(f"{value:g}" for value in row))
    print(f"\nDrift balance has no solution beyond p = {critical_probability():.3f}")
    if not args.no_figure:
        draw(tables)


if __name__ == "__main__":
    main()
