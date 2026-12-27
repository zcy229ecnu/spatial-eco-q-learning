"""Summarize the WP3 calculations into reference/wp3_*_summary.csv and reference/wp3_theory.png.

    python wp3_theory/report.py
"""

import argparse

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments import BASE, CACHE, DT, HOMOGENEOUS_RECOVERY, REFERENCE
from model import saddle_node, sliding_cooperation

INK, MUTED, RULE = "#1f2d3d", "#4f6071", "#e7ebef"
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#b8c2cc"
POINT = ["alpha", "gamma", "epsilon"]

# Learning rule on L = 200 and on rings, four seeds, copied from reference/wp2_waves_summary.csv and
# reference/wp2_ring_summary.csv of WP2 (pull request 11): spiral period (rounds), spiral
# wavelength (sites), period of plane waves of that wavelength (rounds), shortest ring (sites).
WP2 = pd.DataFrame([
    (0.05, 0.996, 0.01, 18960.7, 37.22, 19039.1, 22.25), (0.1, 0.996, 0.01, 9556.8, 37.81, 9591.3, 21.75),
    (0.2, 0.996, 0.01, 4818.7, 38.89, 4847.5, 22.25), (0.3, 0.996, 0.01, 3222.1, 39.83, 3243.6, 22.5),
    (0.5, 0.996, 0.01, 1930.9, 42.66, 1945.3, 24.5), (0.7, 0.996, 0.01, 1363.8, 45.88, 1373.8, 27.5),
    (0.5, 0.99, 0.01, 1246.7, 56.62, 1249.9, 38.5), (0.5, 0.993, 0.01, 1461.7, 49.95, 1468.9, 31.25),
    (0.5, 0.998, 0.01, 2825.7, 39.11, 2850.6, 22.25), (0.5, 0.999, 0.01, 4183.8, 38.42, 4227.0, 20.5),
    (0.5, 0.996, 0.0025, 3856.7, 68.68, 3855.3, 49.0), (0.5, 0.996, 0.005, 2650.1, 51.67, 2657.7, 31.75),
    (0.5, 0.996, 0.02, 1471.3, 39.82, 1489.3, 22.25), (0.5, 0.996, 0.04, 1149.2, 39.60, 1165.3, 24.75),
], columns=[*POINT, "spiral_period", "wavelength", "ring_period", "shortest_ring"])


def summarize_waves():
    """Predicted and measured periods and wavelengths, without and with the recovery level."""
    ring, spiral = (pd.read_csv(REFERENCE / f"wp3_{name}.csv") for name in ("ring", "spiral"))
    rows = []
    for known in WP2.itertuples():
        row = {"alpha": known.alpha, "gamma": known.gamma, "epsilon": known.epsilon,
               "measured_spiral_period": known.spiral_period * known.alpha,
               "measured_ring_period": known.ring_period * known.alpha,
               "measured_wavelength": known.wavelength, "measured_shortest_ring": known.shortest_ring}
        # The bare equations do not depend on alpha.
        for name, alpha, closed in (("bare", 0.5, False), ("closed", known.alpha, True)):
            def choose(table, dt):
                return table[(table.alpha == alpha) & (table.gamma == known.gamma) & (table.dt == dt)
                             & (table.epsilon == known.epsilon) & ((table.recovery > 0) == closed)]
            line = choose(ring, DT)
            line = line[line.alive].sort_values("length")
            wave = choose(spiral, 2 * DT).iloc[0]
            if closed:
                row["recovery_level"] = wave.recovery
            row[f"{name}_ring_period"] = np.interp(known.wavelength, line.length, line.scaled_period)
            row[f"{name}_ring_error"] = row[f"{name}_ring_period"] / row["measured_ring_period"] - 1
            row[f"{name}_shortest_ring"] = line.length.min()
            row[f"{name}_spiral_period"] = wave.scaled_period
            row[f"{name}_spiral_error"] = wave.scaled_period / row["measured_spiral_period"] - 1
            row[f"{name}_wavelength"] = wave.wavelength
            row[f"{name}_cores"] = wave.cores
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_sync():
    """Period = collapse time + age at which the crossings reach a number fixed at the base point."""
    runs = pd.read_csv(REFERENCE / "wp3_sync_runs.csv")
    curves = pd.read_csv(CACHE / "crossings.csv")
    kept = runs[(runs.span >= 0.28) & (runs.variation < 0.1) & (runs.cycles >= 5)]
    measured = kept.groupby(POINT).agg(
        seeds=("seed", "size"), measured_period=("scaled_period", "mean"),
        measured_min=("scaled_period", "min"), measured_max=("scaled_period", "max")).reset_index()
    groups = {key: group for key, group in curves.groupby([*POINT, "start"])}
    base = float(measured.loc[(measured[POINT] == list(BASE)).all(axis=1), "measured_period"].iloc[0])

    def threshold(start):
        group = groups[(*BASE, start)]
        return float(np.interp(base - group.collapse_time.iloc[0], group.age, group.crossings))

    def age_at(group, number):
        # The first age at which the cumulative count exceeds the number.
        return float(np.interp(number, group.crossings + 1e-9 * group.age, group.age, right=np.nan))

    for start, name in ((HOMOGENEOUS_RECOVERY, "predicted_period"), (5.9, "predicted_start_5.9"),
                        (6.1, "predicted_start_6.1")):
        number = threshold(start)
        print(f"Crossings at the base point, recovery at v = {start}: {number:.1f}")
        measured[name] = [groups[(*key, start)].collapse_time.iloc[0] + age_at(groups[(*key, start)], number)
                          for key in measured[POINT].itertuples(index=False, name=None)]
    for factor in (0.5, 2.0):
        number = factor * threshold(HOMOGENEOUS_RECOVERY)
        measured[f"predicted_crossings_x{factor:g}"] = [
            groups[(*key, HOMOGENEOUS_RECOVERY)].collapse_time.iloc[0]
            + age_at(groups[(*key, HOMOGENEOUS_RECOVERY)], number)
            for key in measured[POINT].itertuples(index=False, name=None)]
    measured["error"] = measured.predicted_period / measured.measured_period - 1
    return measured


def period_formula(sync):
    """Fit alpha T = A / (1 - gamma) + B 2 / epsilon at alpha = 0.5, as in the issue, and the
    factor by which other alpha deviate from it. Relative least squares."""
    rows = []
    part = sync[sync.alpha == 0.5]
    for name in ("measured_period", "predicted_period"):
        terms = np.column_stack((1 / (1 - part.gamma), 2 / part.epsilon))
        (a, b), *_ = np.linalg.lstsq(terms / part[name].to_numpy()[:, None], np.ones(len(part)), rcond=None)
        worst = np.abs(terms @ (a, b) / part[name] - 1).max()
        rows.append({"source": name, "A": a, "B": b, "largest_error": worst, "points": len(part)})
    # Both are compared with the formula fitted to the measured periods.
    formula = rows[0]["A"] / (1 - sync.gamma) + rows[0]["B"] * 2 / sync.epsilon
    factors = sync[POINT].assign(measured_factor=sync.measured_period / formula,
                                 predicted_factor=sync.predicted_period / formula)
    return pd.DataFrame(rows), factors


# ---------------------------------------------------------------- figure

def panel(axis, letter, title, note):
    axis.text(0, 1.115, f"{letter}  {title}", transform=axis.transAxes, fontsize=10.5, weight="bold", color=INK)
    axis.text(0, 1.035, note, transform=axis.transAxes, fontsize=8.5, color=MUTED)


def draw_collapse(axis):
    table = pd.read_csv(REFERENCE / "wp3_collapse.csv")
    for name, color in (("0.02", "#86b6ef"), ("0.1", BLUE), ("0.5", "#0d366b")):
        part = table[table.alpha.astype(str) == name]
        axis.plot(part.scaled_time, part.level, color=color, linewidth=2, label=rf"learning rule, $\alpha={name}$")
    bare = table[table.alpha == "equations"]
    axis.plot(bare.scaled_time, bare.level, color=INK, linewidth=1.4, linestyle=(0, (4, 2)), label="equations")
    axis.axhline(saddle_node(), color=MUTED, linewidth=0.8, linestyle=":")
    axis.text(795, saddle_node() - 0.02, "sliding state ends (5.46)", fontsize=8, color=MUTED, ha="right", va="top")
    axis.set(xlabel=r"Scaled time $\alpha t$", ylabel="Value level v", xlim=(0, 800), ylim=(5.3, 7.05))
    axis.legend(frameon=False, fontsize=8, loc="lower right", bbox_to_anchor=(1, 0.12))


def draw_recovery(axis):
    table = pd.read_csv(REFERENCE / "wp3_recovery.csv").groupby("level").agg(
        speed=("invasion_speed", "mean"), measured=("sliding_cooperation", "mean"))
    table = table[(table.index >= 5.95) & (table.index <= 6.25)]
    axis.plot(table.index, 1000 * table.speed, color=BLUE, linewidth=2, marker="o", markersize=6,
              markeredgecolor="white")
    axis.axhline(0, color=MUTED, linewidth=0.8)
    ring = pd.read_csv(REFERENCE / "wp3_ring.csv")
    wave = ring[(ring.gamma == BASE[1]) & (ring.epsilon == BASE[2]) & (ring.recovery == 0)
                & (ring.length == 44) & (ring.dt == DT)].iloc[0]
    for alpha in (0.5, 0.1):
        need = 1000 * alpha * wave.length / wave.scaled_period
        axis.axhline(need, color=ORANGE, linewidth=1.2, linestyle=(0, (4, 2)))
        axis.text(6.25, need + 1.2, rf"speed of the wave at $\alpha={alpha}$", fontsize=8, color=INK, ha="right")
    axis.set(xlabel="Value level v (held fixed)", ylabel="Advance of recovered region\n(sites per 1,000 rounds)")


def draw_ring(axis, waves):
    ring = pd.read_csv(REFERENCE / "wp3_ring.csv")
    ring = ring[ring.alive & (ring.dt == DT) & (ring.gamma == BASE[1]) & (ring.epsilon == BASE[2])]
    bare = ring[ring.recovery == 0]
    axis.plot(bare.length, bare.scaled_period, color=INK, linewidth=1.4, linestyle=(0, (4, 2)), label="equations alone")
    for alpha, color in ((0.05, "#86b6ef"), (0.5, "#0d366b")):
        line = ring[(ring.alpha == alpha) & (ring.recovery > 0)]
        axis.plot(line.length, line.scaled_period, color=color, linewidth=2,
                  label=rf"with recovery level, $\alpha={alpha}$")
        dot = waves[(waves.alpha == alpha) & (waves.gamma == BASE[1]) & (waves.epsilon == BASE[2])].iloc[0]
        axis.scatter(dot.measured_wavelength, dot.measured_ring_period, s=64, color=color, edgecolor="white",
                     linewidth=1.4, zorder=5, label=rf"learning rule, $\alpha={alpha}$ (WP2)")
    axis.set(xlabel="Wavelength (sites)", ylabel=r"Scaled period $\alpha T$", xlim=(10, 80), ylim=(700, 1250))
    axis.legend(frameon=False, fontsize=8, loc="lower right")


def draw_spiral(axis):
    with np.load(CACHE / f"spiral_closed_200_{2 * DT}.npz") as saved:
        axis.imshow(saved["action"], cmap=mpl.colors.LinearSegmentedColormap.from_list(
            "blues", ("#0d366b", "#2a78d6", "#86b6ef", "#f7f9fb")), vmin=0.5, vmax=1, interpolation="nearest")
    axis.set(xticks=[], yticks=[])
    axis.spines[:].set_visible(False)


def draw_periods(axis, waves):
    for name, color, label in (("bare", ORANGE, "equations alone"), ("closed", BLUE, "with recovery level")):
        axis.scatter(waves.measured_ring_period, waves[f"{name}_ring_period"], s=60, color=color,
                     edgecolor="white", linewidth=1.2, label=label, zorder=3)
    axis.plot([500, 2500], [500, 2500], color=MUTED, linewidth=0.9, linestyle=(0, (3, 3)))
    ticks = (600, 1000, 1500, 2000)
    axis.set(xscale="log", yscale="log", xlim=(520, 2600), ylim=(520, 2600))
    for side in (axis.xaxis, axis.yaxis):
        side.set_major_locator(mpl.ticker.FixedLocator(ticks))
        side.set_major_formatter(mpl.ticker.StrMethodFormatter("{x:,.0f}"))
        side.set_minor_locator(mpl.ticker.NullLocator())
    axis.set(xlabel=r"Measured $\alpha T$ (WP2)", ylabel=r"Predicted $\alpha T$")
    axis.legend(frameon=False, fontsize=8, loc="upper left")


def draw_sync(axis, factors):
    line = (factors.gamma == BASE[1]) & (factors.epsilon == BASE[2])
    part = factors[line].sort_values("alpha")
    axis.plot(part.alpha, part.predicted_factor, color=BLUE, linewidth=2, label="theory")
    axis.scatter(part.alpha, part.measured_factor, s=64, color=ORANGE, edgecolor="white", linewidth=1.4,
                 zorder=3, label="learning rule, L = 50")
    axis.axhline(1, color=MUTED, linewidth=0.8, linestyle=":")
    axis.set(xscale="log", xlabel=r"Learning rate $\alpha$", ylabel="Period / two-term formula", ylim=(0.8, 1.9))
    axis.set_xticks((0.05, 0.1, 0.2, 0.3, 0.5, 0.7), ("0.05", "0.1", "0.2", "0.3", "0.5", "0.7"))
    axis.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    axis.legend(frameon=False, fontsize=8, loc="upper right")


def draw(waves, factors):
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.5, "text.color": INK, "axes.labelcolor": INK,
        "axes.edgecolor": "#b8c2cc", "axes.linewidth": 0.6, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.spines.top": False, "axes.spines.right": False})
    figure, axes = plt.subplots(2, 3, figsize=(15.5, 9.6))
    figure.subplots_adjust(left=0.05, right=0.985, top=0.86, bottom=0.065, wspace=0.27, hspace=0.42)
    a, b, c, d, e, f = axes.ravel()
    draw_collapse(a)
    panel(a, "a", "The equations follow the collapse", "Synchronous collapse at the base point. The rule recovers earlier")
    draw_recovery(b)
    panel(b, "b", "Recovered regions invade below v = 6.15", "Actions alternate at a fixed level. No learning rate enters")
    draw_ring(c, waves)
    panel(c, "c", "The recovery level sets the plane-wave period", r"$\gamma=0.996$, $\varepsilon=0.01$")
    draw_spiral(d)
    panel(d, "d", "The reduced equations carry rotating spirals", "200 x 200 sites, dark: collapsed. Wavelength 25, measured 43")
    draw_periods(e, waves)
    panel(e, "e", "Wave periods without a fitted parameter", "14 parameter sets, plane waves at the measured wavelength")
    draw_sync(f, factors)
    panel(f, "f", r"Exploration noise explains the dependence on $\alpha$", r"Synchronous oscillation. One constant, fixed at $\alpha=0.5$")
    for axis in (a, b, c, e, f):
        axis.grid(axis="y", color=RULE, linewidth=0.6)
        axis.set_axisbelow(True)
    figure.text(0.05, 0.972, "Two variables per site give the periods of the waves and of the synchronous oscillation. Spirals form, but too tightly wound",
                fontsize=15, weight="bold", va="top")
    figure.savefig(REFERENCE / "wp3_theory.png", dpi=150, facecolor="white")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-figure", action="store_true", help="Only rebuild the summary tables.")
    options = parser.parse_args()
    waves, sync = summarize_waves(), summarize_sync()
    formula, factors = period_formula(sync)
    sync = sync.merge(factors, on=POINT)
    for name, table in (("waves", waves), ("sync", sync), ("formula", formula)):
        table.to_csv(REFERENCE / f"wp3_{name}_summary.csv", index=False, float_format="%.6g")
        print(f"\n{name}\n{table.round(4).to_string(index=False)}")
    if not options.no_figure:
        draw(waves, factors)


if __name__ == "__main__":
    main()
