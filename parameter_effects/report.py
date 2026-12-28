"""Collect the runs of experiments.py into tables and figures under reference/."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from experiments import (
    ACTIVE, DELTA, DIFFUSION, EPSILON, POINTS, R_MAX, R_MIN, RUNS, SIDES, THETA, jobs, name_of,
)
from measure import REGIMES, classify
from model import Parameters, ROOT, replace

OUT = ROOT / "reference"
NAMES = ["alpha", "gamma", "epsilon", "theta", "delta", "D", "r_min", "r_max", "c", "L", "states"]
LABEL = {"alpha": "学习率 α", "gamma": "折扣因子 γ", "epsilon": "探索率 ε", "theta": "恢复系数 θ",
         "delta": "环境步长 δ", "D": "环境扩散 D", "r_min": "协同因子下限 r_min",
         "r_max": "协同因子上限 r_max", "c": "成本 c", "L": "边长 L"}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]
STYLE = {"stationary": ("#b8b8b8", "o", "平稳"), "synchronous": (SERIES[0], "s", "全局同步"),
         "spiral": (SERIES[1], "o", "螺旋波"), "plane": (SERIES[2], "^", "平面波"),
         "irregular": ("#4a4a4a", "x", "不规则")}
BLUES = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
GROUPS = ("waves", "refine", "causes", "sizes", "large", "maps", "ensembles", "levels", "starts", "learning", "dilemma", "dilemma_large")

plt.rcParams.update({
    "font.family": ["WenQuanYi Zen Hei", "DejaVu Sans"], "font.size": 9, "axes.unicode_minus": False,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.linewidth": 0.6, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "figure.dpi": 100, "savefig.dpi": 200, "savefig.facecolor": "white",
})


def load():
    rows, seen = [], set()
    for group in GROUPS:
        for job in jobs(group):
            path = RUNS / f"{name_of(job)}.json"
            if path in seen or not path.exists():
                continue
            seen.add(path)
            rows.append({"group": group, **json.loads(path.read_text())})
    runs = pd.DataFrame(rows).drop(columns="fc0")
    runs["states"] = runs["states"].fillna(3).astype(int) if "states" in runs else 3
    runs["regime"] = [classify(row) for row in runs.to_dict("records")]
    runs["alpha_period"] = runs["alpha"] * runs["period"]
    runs["core_share"] = runs["cores"] / runs["cores_all"].where(runs["cores_all"] > 0)
    return runs


def summarize(runs):
    keys = NAMES + ["start", "base_rounds"]
    grouped = runs.groupby(keys, sort=True)
    table = grouped.agg(
        seeds=("seed", "size"), rounds_max=("rounds", "max"), settled=("window_check", "sum"),
        cooperation=("cooperation_mean", "mean"), cooperation_min=("cooperation_mean", "min"),
        cooperation_max=("cooperation_mean", "max"), span=("cooperation_span", "mean"),
        environment=("environment_mean", "mean"), state0=("state0", "mean"), switches=("switches", "mean"),
        local_sd=("local_sd", "mean"), synchrony=("synchrony", "mean"),
        collapsed_share=("collapsed_share", "mean"), rhythm=("rhythm", "mean"), period=("period", "median"),
        wavelength=("wavelength", "median"), cores=("cores", "mean"), cores_all=("cores_all", "mean"),
        null_cores=("null_cores", "mean"),
    )
    for regime in REGIMES:
        table[regime] = grouped["regime"].agg(lambda x, r=regime: int((x == r).sum()))
    return table.reset_index()


def along(runs, key, base, start="random"):
    """Runs that differ from base only in key (all values that were scanned)."""
    mask = runs["start"] == start
    for name in NAMES:
        if name != key:
            mask &= np.isclose(runs[name], getattr(base, name))
    return runs[mask].sort_values([key, "seed"])


def scale(ax, key):
    if key in ("epsilon", "delta", "alpha"):
        ax.set_xscale("log")
        ticks = [0.02, 0.1, 0.5, 1] if key == "alpha" else [0.001, 0.01, 0.1] + [1] * (key == "delta")
        ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    elif key == "D":
        ax.set_xscale("symlog", linthresh=3e-4, linscale=0.4)
        ax.set_xticks([0, 1e-3, 1e-2, 1e-1], ["0", "0.001", "0.01", "0.1"])
        ax.set_xlim(-1e-4, 0.4)
    elif key == "theta":
        ax.set_xscale("log")
        ax.set_xticks([0.1, 0.2, 0.5, 1, 2, 5], ["0.1", "0.2", "0.5", "1", "2", "5"])
    elif key == "gamma":
        ax.set_xscale("function", functions=(lambda g: -np.log10(np.clip(1.001 - g, 1e-4, None)),
                                             lambda y: 1.001 - 10.0 ** (-y)))
        ax.set_xticks([0, 0.5, 0.9, 0.99, 0.999], ["0", "0.5", "0.9", "0.99", "0.999"])
        ax.set_xlim(-0.15, 0.9992)
    ax.minorticks_off()
    ax.set_xlabel(LABEL[key])


def save(figure, name):
    figure.savefig(OUT / f"parameter_effects_{name}.png")
    plt.close(figure)


def regime_legend(figure, **where):
    handles = [Line2D([], [], color=color, marker=marker, ls="", ms=6, label=label)
               for color, marker, label in STYLE.values()]
    figure.legend(handles=handles, ncols=5, **where)


def levels_figure(runs):
    """Late cooperation against every parameter, L = 50."""
    panels = [("theta", {}), ("r_max", {}), ("epsilon", {}), ("r_min", {"theta": ACTIVE}),
              ("delta", {"theta": ACTIVE}), ("D", {"theta": ACTIVE}), ("alpha", {}), ("gamma", {})]
    figure, axes = plt.subplots(2, 4, figsize=(13, 6.6), sharey=True, layout="constrained")
    for ax, (key, change) in zip(axes.flat, panels):
        for color, (name, (alpha, gamma)) in zip(SERIES, POINTS.items()):
            base = Parameters(alpha=alpha, gamma=gamma, **change)
            if (key == "alpha" and name in ("slow", "calm")) or (key == "gamma" and name in ("slow", "dips")):
                continue   # the same curve as another point, or gamma = 0.1, which is not in the grid
            data = along(runs, key, base).groupby(key)["cooperation_mean"]
            if not len(data):
                continue
            mean = data.mean()
            ax.fill_between(mean.index, data.min(), data.max(), color=color, alpha=0.2, lw=0)
            ax.plot(mean.index, mean, color=color, lw=1.8, marker="o", ms=3.5)
            ax.axvline(getattr(base, key), color=MUTED, lw=0.8, ls=":")
        scale(ax, key)
        ax.set_title({"alpha": "蓝：γ = 0.996，绿：γ = 0.9", "gamma": "蓝：α = 0.5，紫：α = 0.1"}.get(
            key, f"θ = {ACTIVE}" if change else ""), fontsize=9, color=MUTED)
        ax.set_ylim(0, 1.02)
    for ax in axes[:, 0]:
        ax.set_ylabel("后期平均合作率")
    handles = [Line2D([], [], color=color, lw=2, marker="o", ms=4, label=f"α = {a:g}, γ = {g:g}")
               for color, (a, g) in zip(SERIES, POINTS.values())]
    figure.legend(handles=handles, ncols=4, loc="outside upper center")
    save(figure, "cooperation")


def waves_figure(runs):
    """Local oscillation and spiral waves against the ecological parameters, L = 100."""
    base = replace(Parameters(alpha=0.5, gamma=0.996), L=100)
    active = replace(base, theta=ACTIVE)
    columns = [("epsilon", base), ("r_max", base), ("theta", base), ("delta", active), ("D", active),
               ("r_min", active)]
    rows = [("local_sd", "局部波动（标准差）", (0, 0.17)),
            ("synchrony", "同步度 χ", (0, 1)), ("rhythm", "局部节律强度", (0, 1)),
            ("period", "局部周期（轮）", (500, 8_000)), ("wavelength", "波长（格）", (15, 130)),
            ("core_share", "长寿核占全部奇点", (-0.05, 1.08))]
    figure, axes = plt.subplots(len(rows), len(columns), figsize=(14, 12), sharex="col", sharey="row",
                                layout="constrained")
    for column, (key, point) in enumerate(columns):
        data = along(runs, key, point)
        for row, (value, label, limits) in enumerate(rows):
            ax = axes[row, column]
            shown = data[data["regime"] != "synchronous"] if value in ("wavelength", "core_share") else data
            middle = shown.groupby(key)[value].median()
            ax.plot(middle.index, middle, color="#c8c8c8", lw=1.2, zorder=1)
            for regime, (color, marker, _) in STYLE.items():
                part = shown[shown["regime"] == regime]
                ax.plot(part[key], part[value], ls="", marker=marker, color=color, ms=4.5, alpha=0.9,
                        mew=1.2 if marker == "x" else 0)
            ax.axvline(getattr(point, key), color=MUTED, lw=0.8, ls=":")
            ax.set_ylim(*limits)
            if value == "period":
                ax.set_yscale("log")
                ax.set_yticks([500, 1_000, 2_000, 5_000], ["500", "1000", "2000", "5000"])
                ax.minorticks_off()
            if column == 0:
                ax.set_ylabel(label)
        scale(axes[-1, column], key)
        axes[0, column].set_title(f"θ = {point.theta:g}" if key != "theta" else "", fontsize=9, color=MUTED)
        for ax in axes[:-1, column]:
            ax.set_xlabel("")
    regime_legend(figure, loc="outside upper center")
    save(figure, "waves")


def heat(ax, table, cmap, **limits):
    image = ax.pcolormesh(np.arange(table.shape[1] + 1), np.arange(table.shape[0] + 1), table.values,
                          cmap=cmap, edgecolors="white", linewidth=0.6, **limits)
    ax.set_xticks(np.arange(table.shape[1]) + 0.5, [f"{v:g}" for v in table.columns], rotation=90, fontsize=7)
    ax.set_yticks(np.arange(table.shape[0]) + 0.5, [f"{v:g}" for v in table.index], fontsize=7)
    ax.grid(False)
    ax.set_xlabel(LABEL[table.columns.name])
    ax.set_ylabel(LABEL[table.index.name])
    return image


def regime_map(ax, table):
    colors = ListedColormap([STYLE[name][0] for name in REGIMES])
    codes = table.map(lambda name: REGIMES.index(name) if isinstance(name, str) else np.nan)
    heat(ax, codes.astype(float), colors, vmin=-0.5, vmax=len(REGIMES) - 0.5)


def majority(names):
    return names.value_counts().index[0]


def regime_patches(figure):
    handles = [Line2D([], [], color=color, marker="s", ls="", ms=8, label=label)
               for color, _, label in STYLE.values()]
    figure.legend(handles=handles, ncols=5, loc="outside upper center")


def maps_figure(runs):
    runs = runs[(runs["group"] == "maps") | ((runs["L"] == 100) & (runs["start"] == "random"))]
    base = replace(Parameters(alpha=0.5, gamma=0.996), L=100)
    grid = pd.DataFrame([job[0].__dict__ for job in jobs("maps")])
    figure, axes = plt.subplots(2, 3, figsize=(14, 8.4), layout="constrained")
    for column, (y, x) in enumerate((("theta", "r_max"), ("epsilon", "r_max"), ("theta", "D"))):
        mask = runs["alpha"] == 0.5
        for name in NAMES:
            if name not in (x, y):
                mask &= np.isclose(runs[name], getattr(base, name))
        part = runs[mask]
        # Only the lattice of the map itself: the one-at-a-time scans have extra values.
        on = grid[np.all([np.isclose(grid[name], getattr(base, name)) for name in NAMES
                          if name not in (x, y)], axis=0)]
        part = part[part[x].isin(on[x]) & part[y].isin(on[y])]
        level = part.pivot_table(index=y, columns=x, values="cooperation_mean")
        image = heat(axes[0, column], level, BLUES, vmin=0, vmax=1)
        regime_map(axes[1, column], part.pivot_table(index=y, columns=x, values="regime", aggfunc=majority))
    figure.colorbar(image, ax=axes[0], label="平均合作率", shrink=0.9, pad=0.01)
    regime_patches(figure)
    save(figure, "maps")


def learning_figure(runs):
    # Reference points of the plane are also part of other groups, so select by value.
    grid = pd.DataFrame([job[0].__dict__ for job in jobs("learning")])
    mask = (runs["start"] == "random") & runs["alpha"].isin(grid["alpha"]) & runs["gamma"].isin(grid["gamma"])
    for name in NAMES[2:]:
        mask &= np.isclose(runs[name], getattr(Parameters(), name))
    part = runs[mask]
    figure, axes = plt.subplots(1, 3, figsize=(14, 5.2), layout="constrained")
    for ax, value, title, limits in ((axes[0], "cooperation_mean", "平均合作率", (0.6, 1)),
                                     (axes[1], "cooperation_span", "全局波动跨度 P95 − P5", (0, 0.45))):
        table = part.pivot_table(index="alpha", columns="gamma", values=value)
        figure.colorbar(heat(ax, table, BLUES, vmin=limits[0], vmax=limits[1]), ax=ax, shrink=0.8)
        ax.set_title(title, fontsize=10)
    regime_map(axes[2], part.pivot_table(index="alpha", columns="gamma", values="regime", aggfunc=majority))
    axes[2].set_title("时空状态（L = 50，种子多数）", fontsize=10)
    regime_patches(figure)
    save(figure, "learning")


def causes_figure(runs):
    """Observed environmental states x payoff feedback. L = 100, alpha = 0.5, gamma = 0.996."""
    arms = [("三档状态 + 收益反馈（原模型）", 3, 4.0), ("三档状态，收益固定", 3, 8.0),
            ("单一状态 + 收益反馈", 1, 4.0), ("单一状态，收益固定", 1, 8.0)]
    thetas = (0.4, 0.5, 0.6, 0.7, 0.8)
    figure, axes = plt.subplots(1, 4, figsize=(14, 3.9), layout="constrained")
    for color, (label, states, r_min) in zip(SERIES, arms):
        data = along(runs, "theta", replace(Parameters(alpha=0.5, L=100), states=states, r_min=r_min))
        # No assigned period: no cores that last. Synchronous runs have no cores to judge.
        data = data[data["theta"].isin(thetas)].assign(
            core_share=lambda d: d["core_share"].fillna(0).where(d["regime"] != "synchronous"))
        for ax, value in zip(axes, ("core_share", "rhythm", "period", "cooperation_mean")):
            ax.plot(data.groupby("theta")[value].mean(), color=color, marker="o", ms=5, lw=1.8, label=label)
    for ax, label in zip(axes, ("长寿核占全部奇点", "局部节律强度", "局部周期（轮）", "平均合作率")):
        ax.set_xlabel(LABEL["theta"])
        ax.set_ylabel(label)
        ax.set_xticks(thetas)
    axes[2].set_ylim(0, 3_800)
    figure.legend(*axes[0].get_legend_handles_labels(), ncols=4, loc="outside upper center")
    save(figure, "causes")


def sizes_figure(runs):
    figure, axes = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained")
    for color, name in ((SERIES[0], "wave"), (SERIES[1], "slow")):
        alpha, gamma = POINTS[name]
        data = along(runs, "L", Parameters(alpha=alpha, gamma=gamma)).groupby("L")
        label = f"α = {alpha:g}, γ = {gamma:g}"
        axes[0].plot(data["cooperation_mean"].mean(), color=color, marker="o", ms=5, lw=1.8, label=label)
        axes[1].plot(data["cooperation_span"].mean(), color=color, marker="o", ms=5, lw=1.8)
        axes[2].plot(data["regime"].agg(lambda x: (x == "synchronous").mean()), color=color, marker="o", ms=5, lw=1.8)
    for ax, label in zip(axes, ("平均合作率", "全局波动跨度", "全局同步的种子比例")):
        ax.set_xlabel(LABEL["L"])
        ax.set_ylabel(label)
    axes[0].set_ylim(0.85, 0.95)
    axes[0].legend()
    save(figure, "sizes")


def dilemma_figure(runs):
    """r_max = 4.8, where contributing costs more than it returns even in a full environment."""
    figure, axes = plt.subplots(1, 5, figsize=(14, 3.6), sharey=True, layout="constrained")
    for ax, key in zip(axes, ("D", "delta", "r_min", "epsilon", "theta")):
        for color, (name, (alpha, gamma)) in zip(SERIES, POINTS.items()):
            base = Parameters(alpha=alpha, gamma=gamma, r_max=4.8, L=100 if name == "wave" else 50)
            data = along(runs, key, base)
            ax.plot(data.groupby(key)["cooperation_mean"].mean(), color=color, lw=1.8)
            ax.plot(data[key], data["cooperation_mean"], ls="", marker="o", ms=4, color=color, alpha=0.8, mew=0)
        ax.axvline(getattr(base, key), color=MUTED, lw=0.8, ls=":")
        scale(ax, key)
    axes[0].set_ylim(0, 1.02)
    axes[0].set_ylabel("后期平均合作率")
    handles = [Line2D([], [], color=color, lw=2, marker="o", ms=4,
                      label=f"α = {a:g}, γ = {g:g}, L = {100 if name == 'wave' else 50}")
               for color, (name, (a, g)) in zip(SERIES, POINTS.items())]
    figure.legend(handles=handles, ncols=4, loc="outside upper center")
    save(figure, "dilemma")


def dilemma_waves_figure(runs):
    """How far below r_max = 5 do long-lived cores reach? L = 200."""
    base = Parameters(alpha=0.5, gamma=0.996, L=200)
    figure, axes = plt.subplots(1, 5, figsize=(15, 3.3), layout="constrained",
                                gridspec_kw={"width_ratios": [1.45, 1, 1, 1, 1]})
    for color, theta, label in ((SERIES[0], 1.0, "θ = 1"), (SERIES[1], 9.0, "θ = 9，环境保持饱和")):
        data = along(runs, "r_max", replace(base, theta=theta))
        data = data[(data["r_max"] <= 6)].assign(core_share=lambda d: d["core_share"].fillna(0))
        axes[0].plot(data.groupby("r_max")["core_share"].mean(), color=color, lw=1.8, label=label)
        axes[0].plot(data["r_max"], data["core_share"], ls="", marker="o", ms=4, color=color, alpha=0.8, mew=0)
    axes[0].axvline(5, color=MUTED, lw=0.8, ls=":")
    axes[0].axhline(0.5, color=MUTED, lw=0.8, ls=":")
    axes[0].set_ylim(-0.03, 1)
    axes[0].set_xlabel(LABEL["r_max"])
    axes[0].set_ylabel("长寿核占全部奇点")
    axes[0].legend(loc="lower right")
    paths = {(job[0], job[1]): RUNS / f"{name_of(job)}.npz" for job in jobs("dilemma_large") + jobs("sizes")}
    show = [("r_max = 4.8", {"r_max": 4.8}), ("r_max = 4.8, D = 0.1", {"r_max": 4.8, "D": 0.1}),
            ("r_max = 4.9, θ = 9", {"r_max": 4.9, "theta": 9.0}), ("r_max = 8", {})]
    for ax, (title, change) in zip(axes[1:], show):
        ax.axis("off")
        ax.set_title(title, fontsize=10)
        with np.load(paths[replace(base, **change), 2026]) as data:
            image = ax.imshow(data["frames"][-1] / 200.0, cmap=BLUES, vmin=0.3, vmax=1, interpolation="nearest")
    figure.colorbar(image, ax=axes[-1], label="最后 50 轮的局部合作率", shrink=0.8)
    save(figure, "dilemma_waves")


def gallery_figure():
    """Last 50-round cooperation field at L = 200."""
    show = [("基准", {}), ("ε = 0.001", {"epsilon": 0.001}), ("ε = 0.003", {"epsilon": 0.003}),
            ("ε = 0.1", {"epsilon": 0.1}), ("ε = 0.2", {"epsilon": 0.2}), ("r_max = 5.0", {"r_max": 5.0}),
            ("r_max = 5.4", {"r_max": 5.4}), ("θ = 0.7", {"theta": 0.7}), ("θ = 0.6", {"theta": 0.6}),
            ("θ = 0.5", {"theta": 0.5}), ("θ = 0.6, D = 0.05", {"theta": 0.6, "D": 0.05}),
            ("θ = 0.6, D = 0.25", {"theta": 0.6, "D": 0.25})]
    table = {(job[0], job[1]): RUNS / f"{name_of(job)}.npz" for job in jobs("large") + jobs("sizes")}
    figure, axes = plt.subplots(3, 4, figsize=(12, 9.4), layout="constrained")
    for ax, (title, change) in zip(axes.flat, show):
        path = table[Parameters(**{"alpha": 0.5, "gamma": 0.996, "L": 200, **change}), 2026]
        ax.axis("off")
        ax.set_title(title, fontsize=10)
        if path.exists():
            with np.load(path) as data:
                image = ax.imshow(data["frames"][-1] / 200.0, cmap=BLUES, vmin=0.3, vmax=1, interpolation="nearest")
    figure.colorbar(image, ax=axes, label="最后 50 轮的局部合作率", shrink=0.6)
    save(figure, "gallery")


def main():
    runs = load()
    OUT.mkdir(exist_ok=True)
    runs.round(6).to_csv(OUT / "parameter_effects_runs.csv", index=False)
    summary = summarize(runs)
    summary.round(6).to_csv(OUT / "parameter_effects_summary.csv", index=False)
    print(runs.groupby("group").agg(runs=("seed", "size"), settled=("window_check", "mean")))
    levels_figure(runs)
    waves_figure(runs)
    maps_figure(runs)
    learning_figure(runs)
    causes_figure(runs)
    sizes_figure(runs)
    dilemma_figure(runs)
    dilemma_waves_figure(runs)
    gallery_figure()


if __name__ == "__main__":
    main()
