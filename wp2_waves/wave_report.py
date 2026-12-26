"""Summarize the WP2 runs and draw the figure.

    python wp2_waves/wave_report.py

Reads reference/wp2_*.csv and writes reference/wp2_*_summary.csv. Lifetimes, core tracks and
the figure also need checkpoints/, so wave_experiments.py must have been run on this machine.
"""

import argparse

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import chi2

from wave_experiments import BASE, CACHE, PERIODS, REFERENCE, RING_WIDTH, SLOW, SYNCHRONOUS, WINDOW, path_of

INK, MUTED, RULE = "#1f2d3d", "#4f6071", "#e7ebef"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
BLUES = LinearSegmentedColormap.from_list("blues", ("#0d366b", "#2a78d6", "#86b6ef", "#f7f9fb"))
POINT = ["alpha", "gamma", "epsilon"]
BOOTSTRAP = 1_000
NUCLEATING = (0.5, 0.99, 0.01)
LONG_LIVED = 1.0   # Periods. Shorter tracks are at the resolution of the band-pass filter.


def load(name):
    return pd.read_csv(REFERENCE / f"wp2_{name}.csv", encoding="utf-8-sig")


def logistic_midpoint(length, outcome):
    """L at which a falling logistic curve crosses one half, by maximum likelihood."""
    length, outcome = np.asarray(length, float), np.asarray(outcome, float)

    def loss(parameters):
        middle, width = parameters[0], np.exp(parameters[1])
        z = (length - middle) / width
        # The weak prior on the width keeps perfectly separated samples finite.
        return np.sum(outcome * np.logaddexp(0, z) + (1 - outcome) * np.logaddexp(0, -z)) \
            + 0.5 * (parameters[1] - np.log(5)) ** 2

    start = length[outcome > 0.5].max(initial=length.min())
    fits = [minimize(loss, (middle, np.log(5)), method="Nelder-Mead") for middle in (start, length.mean())]
    return min(fits, key=lambda fit: fit.fun).x[0]


def summarize_sync(runs):
    rows = []
    rng = np.random.default_rng(0)
    for point, group in runs.groupby(POINT):
        estimate = logistic_midpoint(group["side"], group["synchronous"])
        seeds = group["seed"].unique()
        by_seed = {seed: part for seed, part in group.groupby("seed")}
        draws = []
        for _ in range(BOOTSTRAP):
            sample = pd.concat([by_seed[seed] for seed in rng.choice(seeds, len(seeds))])
            draws.append(logistic_midpoint(sample["side"], sample["synchronous"]))
        low, high = np.quantile(draws, (0.025, 0.975))
        rows.append(dict(zip(POINT, point), half_side=estimate, half_side_low=low, half_side_high=high,
                         seeds=len(seeds), sync_to_wave=int(group["sync_to_wave"].sum())))
    return pd.DataFrame(rows)


def ring_curve(ring, point):
    """Median period of the plane wave at each ring length that at least half of the seeds reach."""
    rows = ring[(ring[POINT] == list(point)).all(axis=1) & ring["alive"]]
    table = rows.groupby("length")["period"].agg(["median", "size"])
    return table.loc[table["size"] >= ring["seed"].nunique() / 2, "median"]


def summarize_ring(ring):
    """Length of the shortest ring that still carries the wave, and the wave's speed on it."""
    rows = []
    for (*point, width), group in ring[ring["alive"]].groupby([*POINT, "width"]):
        last = group.loc[group.groupby("seed")["length"].idxmin()]
        rows.append(dict(zip(POINT, point), width=width, seeds=len(last), shortest_ring=last["length"].mean(),
                         shortest_ring_min=last["length"].min(), shortest_ring_max=last["length"].max(),
                         shortest_period=last["period"].mean(),
                         speed_on_shortest=(last["length"] / last["period"]).mean()))
    return pd.DataFrame(rows)


def tracks_of(point, side, seeds):
    """Observed lifetimes in periods of all cores of these runs, and whether they outlast the recording.

    A core that exists in the first frame counts from there. For an exponential law its remaining
    lifetime has the same distribution as that of a new core.
    """
    table = []
    for seed in seeds:
        with np.load(path_of("waves", dict(side=side, seed=seed), (point,))) as saved:
            for name in ("every", "strong"):
                spans = saved[name]
                end = spans[:, 1].max(initial=0)
                table.append(pd.DataFrame({
                    "rule": name, "seed": seed, "life": spans[:, 1] - spans[:, 0],
                    "cut": spans[:, 1] == end}))
    return pd.concat(table)


def summarize_waves(runs, ring):
    rows = []
    for (*point, side), group in runs.groupby([*POINT, "side"]):
        point = tuple(point)
        # A run without cores carries a plane wave, whose wavelength is set by the lattice.
        plane = group["cores_every"] < 1
        row = dict(zip(POINT, point), side=side, seeds=len(group), plane_wave_seeds=int(plane.sum()))
        group = group[~plane]
        for name in ("period", "rhythm", "synchrony", "wavelength", "front_speed", "cooperation"):
            row[name] = group[name].mean()
            if name in ("period", "wavelength", "front_speed"):
                row[f"{name}_min"], row[f"{name}_max"] = group[name].min(), group[name].max()
        row["speed_times_period"] = (group["front_speed"] * group["period"]).mean()
        for name in ("cores_every", "cores_strong"):
            row[f"{name}_per_10k"] = group[name].mean() / side ** 2 * 1e4
        tracked = tracks_of(point, side, group["seed"])
        for rule, part in tracked.groupby("rule"):
            lasting = part[part["life"] >= LONG_LIVED]
            ends = int((~lasting["cut"]).sum())
            # Exponential estimate with cut tracks: time at risk beyond LONG_LIVED per death.
            risk = float((lasting["life"] - LONG_LIVED).sum())
            row[f"life_{rule}"] = risk / ends if ends else np.inf if risk else np.nan
            row[f"deaths_{rule}"] = ends
            row[f"lasting_share_{rule}"] = lasting["life"].sum() / part["life"].sum()
        # Period of a plane wave as long as the wavelength of the spirals.
        curve = ring_curve(ring, point)
        row["ring_period_at_wavelength"] = np.interp(row["wavelength"], curve.index, curve)
        rows.append(row)
    return pd.DataFrame(rows)


def spiral_end(chi, cores):
    """Window in which the last spiral has gone, or -1, and what the run ends in."""
    spirals = (np.asarray(chi) < SYNCHRONOUS) & (np.nan_to_num(cores) > 0)
    if spirals[-1]:
        return -1, "spirals"
    last = np.flatnonzero(spirals)
    return int(last[-1]) + 1 if len(last) else 0, "synchrony" if chi[-1] >= SYNCHRONOUS else "plane wave"


def long_runs(long):
    """Fate, number of cores and local period of every long run from a random start."""
    rows = []
    for run in long[long["start"] == "random"].itertuples():
        point = (run.alpha, run.gamma, run.epsilon)
        with np.load(path_of("long", dict(side=run.side, seed=run.seed, start="random"), (point,))) as saved:
            chi, cores, periods = saved["chi"], saved["cores"], saved["periods"]
        end, fate = spiral_end(chi, cores)
        row = dict(zip(POINT, point), side=run.side, seed=run.seed, periods_run=run.windows * WINDOW,
                   spirals_end=end * WINDOW if end >= 0 else np.nan, fate=fate, final_period=periods[-1])
        middle = len(cores) // 2
        for name, part in (("start", cores[1:6]), ("middle", cores[middle - 2:middle + 3]), ("end", cores[-5:])):
            row[f"cores_{name}"] = np.nanmedian(part) if np.isfinite(part).any() else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def lifetimes(fates):
    """Exponential lifetime of the spirals on each lattice.

    The clock starts after two windows. Runs without spirals by then are counted, not averaged.
    """
    rows = []
    for (*point, side), group in fates.groupby([*POINT, "side"]):
        ends = group["spirals_end"].fillna(group["periods_run"])
        late = ends > 2 * WINDOW
        events = int((late & group["spirals_end"].notna()).sum())
        exposure = float((ends[late] - 2 * WINDOW).sum())
        rows.append(dict(zip(POINT, point), side=side, seeds=len(group), spirals_formed=int(late.sum()),
                         spirals_ended=events, periods_observed=exposure,
                         lifetime_periods=exposure / events if events else np.inf,
                         # Exact 95% interval of an exponential rate from this many events.
                         lifetime_low=2 * exposure / chi2.ppf(0.975, 2 * events + 2),
                         lifetime_high=2 * exposure / chi2.ppf(0.025, 2 * events) if events else np.inf,
                         **{f"ends_in_{name.replace(' ', '_')}": int((group["fate"] == name).sum())
                            for name in ("synchrony", "plane wave", "spirals")}))
    return pd.DataFrame(rows)


def synchronous_starts(long):
    started = long[long["start"] == "synchronous"]
    return started.groupby("side").agg(
        seeds=("seed", "size"), synchronous_at_end=("synchronous", "sum"),
        final_synchrony_min=("final_synchrony", "min"),
        final_synchrony_max=("final_synchrony", "max")).reset_index()


def panel(axis, letter, title, note=""):
    axis.text(0, 1.115, f"{letter}  {title}", transform=axis.transAxes, fontsize=10.5, weight="bold", color=INK)
    axis.text(0, 1.035, note, transform=axis.transAxes, fontsize=8.5, color=MUTED)


def at(table, point, side=200):
    return table[(table[POINT] == list(point)).all(axis=1) & (table["side"] == side)].iloc[0]


def draw_cores(axis):
    from measure import winding
    labels = dict(side=200, seed=2026)
    with np.load(path_of("waves", labels, (SLOW,))) as saved:
        axis.imshow(saved["picture"], cmap=BLUES, vmin=0.4, vmax=1, interpolation="nearest")
        charge = winding(saved["phase"])
    for sign, color in ((1, ORANGE), (-1, AQUA)):
        row, col = np.nonzero(charge == sign)
        axis.scatter(col + 0.5, row + 0.5, s=52, color=color, edgecolor="white", linewidth=1.4)
    axis.set(xticks=[], yticks=[])
    panel(axis, "a", "Spiral cores on a cooperation field",
          r"$\alpha=0.1,\ \gamma=0.996,\ L=200$. Dots: cores of either rotation sense")


def draw_selection(axis, ring, waves):
    named = (((0.5, 0.99, 0.01), AQUA, r"$\gamma=0.99$"), (BASE, BLUE, "base"),
             ((0.5, 0.996, 0.0025), ORANGE, r"$\varepsilon=0.0025$"))
    for point, color, name in named:
        curve = ring_curve(ring, point)
        axis.plot(curve.index, curve, color=color, linewidth=2)
        spiral = at(waves, point)
        axis.scatter(spiral["wavelength"], spiral["period"], s=80, color=color, edgecolor="white",
                     linewidth=1.5, zorder=3)
        axis.text(163, curve.iloc[-1], name, va="center", fontsize=8.5)
    axis.legend(handles=[Line2D([], [], color=MUTED, linewidth=2, label="Plane wave on a ring"),
                         Line2D([], [], color=MUTED, marker="o", markersize=8, linewidth=0, label="Spirals, L = 200")],
                frameon=False, fontsize=8, loc="upper left")
    axis.set(xlabel="Wavelength or ring length (sites)", ylabel="Period (rounds)", xlim=(20, 190), ylim=(0, None))
    axis.grid(axis="y", color=RULE, linewidth=0.6)


def draw_scan(axis, waves):
    waves = waves[waves["side"] == 200]
    series = (("alpha", BLUE, r"learning rate $\alpha$"), ("gamma", ORANGE, r"discount $\gamma$"),
              ("epsilon", AQUA, r"exploration $\varepsilon$"))
    for name, color, label in series:
        others = [k for k in range(3) if POINT[k] != name]
        rows = waves[np.all([waves[POINT[k]] == BASE[k] for k in others], axis=0)].sort_values(name)
        axis.plot(rows["period"], rows["wavelength"], color=color, linewidth=2, label=label)
        axis.scatter(rows["period"], rows["wavelength"], s=50, color=color, edgecolor="white", linewidth=1.2, zorder=3)
        for row in rows.iloc[[0, -1]].itertuples():
            value = getattr(row, name)
            axis.annotate(f"{value:g}", (row.period, row.wavelength), xytext=(-10 if value == 0.7 else 0, -14 if value in (0.04, 0.999) else 7),
                          textcoords="offset points", ha="center", fontsize=8, color=MUTED)
    axis.set_xscale("log")
    axis.set_xticks((1_000, 2_000, 5_000, 10_000, 20_000), ("1,000", "2,000", "5,000", "10,000", "20,000"))
    axis.minorticks_off()
    axis.set(xlabel="Spiral period (rounds)", ylabel="Wavelength (sites)", ylim=(0, 75))
    axis.grid(axis="y", color=RULE, linewidth=0.6)
    axis.legend(frameon=False, fontsize=8, loc="lower right")


STYLE = {"font.family": "DejaVu Sans", "font.size": 8.5, "text.color": INK, "axes.labelcolor": INK,
         "axes.edgecolor": "#b8c2cc", "axes.linewidth": 0.6, "xtick.color": MUTED, "ytick.color": MUTED,
         "axes.spines.top": False, "axes.spines.right": False}


NAMES = {BASE: "base", SLOW: r"$\alpha=0.1$", (0.5, 0.99, 0.01): r"$\gamma=0.99$",
         (0.5, 0.996, 0.0025): r"$\varepsilon=0.0025$", (0.5, 0.999, 0.01): r"$\gamma=0.999$",
         (0.5, 0.996, 0.04): r"$\varepsilon=0.04$"}


def draw_sync(axis, sync):
    """Share of synchronous runs against side. Three points in color, the others in gray."""
    colors = {BASE: BLUE, (0.5, 0.99, 0.01): AQUA, (0.5, 0.996, 0.0025): ORANGE}
    for point, group in sync.groupby(POINT):
        share = group.groupby("side")["synchronous"].mean()
        color = colors.get(point, "#b8c2cc")
        axis.plot(share.index, 100 * share, color=color, linewidth=2, zorder=3 if point in colors else 1)
        axis.scatter(share.index, 100 * share, s=34, color=color, edgecolor="white", linewidth=1,
                     zorder=4 if point in colors else 2)
    axis.legend(handles=[*(Line2D([], [], color=color, linewidth=2, marker="o", markersize=6, label=NAMES[point])
                           for point, color in colors.items()),
                         Line2D([], [], color="#b8c2cc", linewidth=2, marker="o", markersize=6,
                                label=", ".join(NAMES[p] for p in NAMES if p not in colors))],
                frameon=False, fontsize=8, loc="upper right", ncols=2)
    axis.set(xlabel="Side of the lattice L", ylabel="Synchronous seeds (%)", ylim=(-3, 135),
             yticks=range(0, 101, 20))
    axis.grid(axis="y", color=RULE, linewidth=0.6)


def draw_h3(axis, summary):
    y = summary["half_side"]
    series = (("shortest_ring", BLUE, "Shortest ring that carries a wave"), ("wavelength", ORANGE, "Spiral wavelength"))
    for name, color, label in series:
        axis.errorbar(summary[name], y, yerr=(y - summary["half_side_low"], summary["half_side_high"] - y),
                      fmt="none", ecolor=color, elinewidth=1.4)
        axis.scatter(summary[name], y, s=64, color=color, edgecolor="white", linewidth=1.4, zorder=3, label=label)
    for row in summary.itertuples():
        if row.shortest_ring > 30:
            axis.annotate(NAMES[row.alpha, row.gamma, row.epsilon], (row.shortest_ring, row.half_side),
                          xytext=(-9, 7), textcoords="offset points", fontsize=8.5, ha="right")
    axis.plot([0, 80], [0, 80], color=MUTED, linewidth=0.9, linestyle=(0, (3, 3)))
    axis.text(77, 73, "equal", fontsize=8, color=MUTED, rotation=38, ha="right", va="top")
    axis.set(xlabel="Length (sites)", ylabel="Side with 50% synchrony (sites)", xlim=(0, 80), ylim=(0, 100))
    axis.legend(frameon=False, fontsize=8, loc="lower right")
    axis.grid(axis="y", color=RULE, linewidth=0.6)


def draw_lifetimes(axis, fates):
    """Share of all seeds that still have spirals."""
    fates = fates[(fates[POINT] == list(BASE)).all(axis=1)]
    sides, ends = sorted(fates["side"].unique()), {}
    for side, color in zip(sides, plt.get_cmap("Blues")(np.linspace(0.3, 1, len(sides)))):
        group = fates[fates["side"] == side]
        end = group["periods_run"].max()
        times = np.sort(group["spirals_end"].dropna())
        left = 100 * (1 - np.arange(len(times) + 1) / len(group))
        axis.step([0, *times, end], [*left, left[-1]], where="post", color=color, linewidth=2)
        ends.setdefault((end, left[-1]), []).append(f"{side}")
    for (end, height), names in ends.items():
        axis.text(end + 40, height + (3 if end < 1_000 else 0), "L = " + ", ".join(names), fontsize=8, va="bottom" if end < 1_000 else "center")
    axis.set(xlabel="Time (wave periods)", ylabel="Seeds that still have spirals (%)", ylim=(-3, 104), xlim=(0, 3_000))
    axis.grid(axis="y", color=RULE, linewidth=0.6)


def draw_core_numbers(axis):
    for point, color, label in ((BASE, BLUE, "base"), (NUCLEATING, AQUA, r"$\gamma=0.99$")):
        curves = []
        for path in sorted(CACHE.glob(path_of("long", dict(side=200, seed="*", start="random"), (point,)).name)):
            with np.load(path) as saved:
                curves.append(saved["cores"])
        time = (np.arange(len(curves[0])) + 0.5) * WINDOW
        for curve in curves:
            axis.plot(time[1:], curve[1:], color=color, linewidth=0.7, alpha=0.4)
        axis.plot(time[1:], np.mean(curves, axis=0)[1:], color=color, linewidth=2.2, label=label)
    axis.set(xlabel="Time (wave periods)", ylabel="Spiral cores on the lattice", ylim=(0, None), xlim=(0, None))
    axis.legend(frameon=False, fontsize=8, loc="upper right")
    axis.grid(axis="y", color=RULE, linewidth=0.6)


def draw_tracks(axis):
    """Survival of core tracks with and without the amplitude rule (product-limit estimate)."""
    tracked = tracks_of(BASE, 200, range(2026, 2030))
    for rule, color, label in (("every", BLUE, "every phase singularity"),
                               ("strong", ORANGE, "only strong amplitude (diagnose.py)")):
        part = tracked[tracked["rule"] == rule].sort_values("life")
        at_risk = len(part) - np.arange(len(part))
        survival = np.cumprod(1 - (~part["cut"]).to_numpy() / at_risk)
        axis.step([0.02, *part["life"].clip(lower=0.02)], [100, *(100 * survival)], where="post",
                  color=color, linewidth=2, label=label)
    axis.set_xscale("log")
    axis.set_xticks((0.1, 1, 10, 100), ("0.1", "1", "10", "100"))
    axis.set(xlabel="Lifetime (wave periods)", ylabel="Tracks that last longer (%)", ylim=(-3, 104), xlim=(0.02, 110))
    axis.legend(frameon=False, fontsize=8, loc="center right", bbox_to_anchor=(1, 0.42))
    axis.grid(axis="y", color=RULE, linewidth=0.6)


def draw(tables, runs):
    mpl.rcParams.update(STYLE)
    figure, axes = plt.subplots(2, 4, figsize=(20, 9.6))
    figure.subplots_adjust(left=0.035, right=0.985, top=0.855, bottom=0.065, wspace=0.24, hspace=0.42)
    top, low = axes
    draw_cores(top[0])
    draw_scan(top[1], tables["waves"])
    panel(top[1], "b", r"The wavelength depends on $\gamma$ and $\varepsilon$, hardly on $\alpha$",
          "L = 200, mean of 4 seeds. Each line varies one parameter")
    draw_selection(top[2], runs["ring"], tables["waves"])
    panel(top[2], "c", "Spirals obey the plane-wave relation", "Lines end near the shortest ring that carries a wave")
    draw_tracks(top[3])
    panel(top[3], "d", "The amplitude rule cuts cores into pieces", "Base point, L = 200, 4 seeds, recorded for 94 periods")
    draw_sync(low[0], runs["sync"])
    panel(low[0], "e", "Random starts on large lattices do not synchronize",
          f"State after 100 periods, {runs['sync']['seed'].nunique()} seeds per side")
    draw_h3(low[1], tables["sync"])
    panel(low[1], "f", "The crossover side grows with the wave's length", "Bars: 95% bootstrap interval over seeds")
    draw_lifetimes(low[2], tables["long_runs"])
    panel(low[2], "g", "Spirals live longer on larger lattices", "Base point, random starts, 20 / 12 / 4 seeds")
    draw_core_numbers(low[3])
    panel(low[3], "h", "Cores annihilate slowly in pairs", "L = 200. Thin: single seeds. Thick: mean of 4 seeds")
    figure.text(0.035, 0.972, "Spirals replace synchrony on lattices wider than about one wavelength, and last longer the larger the lattice",
                fontsize=16, weight="bold", va="top")
    figure.savefig(REFERENCE / "wp2_waves.png", dpi=150, facecolor="white")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-figure", action="store_true", help="Only rebuild the summary tables.")
    args = parser.parse_args()
    runs = {name: load(name) for name in ("waves", "ring", "sync", "long")}
    base = runs["long"][(runs["long"][POINT] == list(BASE)).all(axis=1)]
    widths = summarize_ring(runs["ring"])
    ring = widths[widths["width"] == RING_WIDTH]
    runs["ring"] = runs["ring"][runs["ring"]["width"] == RING_WIDTH]
    tables = dict(
        ring=widths, waves=summarize_waves(runs["waves"], runs["ring"]),
        sync=summarize_sync(runs["sync"]).merge(ring[[*POINT, "shortest_ring"]], on=POINT),
        long_runs=long_runs(runs["long"]), synchronous_start=synchronous_starts(base))
    tables["lifetime"] = lifetimes(tables["long_runs"])
    large = tables["waves"][tables["waves"]["side"] == 200]
    tables["sync"] = tables["sync"].merge(large[[*POINT, "wavelength"]], on=POINT)
    for name in ("shortest_ring", "wavelength"):
        tables["sync"][f"half_side_over_{name}"] = tables["sync"]["half_side"] / tables["sync"][name]
    for name, table in tables.items():
        table.to_csv(REFERENCE / f"wp2_{name}{'' if name == 'long_runs' else '_summary'}.csv", index=False, encoding="utf-8-sig", float_format="%.6g")
        print(f"\n{name}\n{table.round(4).to_string(index=False)}")
    if not args.no_figure:
        draw(tables, runs)


if __name__ == "__main__":
    main()
