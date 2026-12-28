"""Tables and figures for the order of the cooperation transition (reference/transition_*)."""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments import RUNS, name_of
from measure import classify
from model import CACHE
from report import BLUES, INK, MUTED, OUT, SERIES
import transition
from transition import BOTH, JUMP, WAVE

FRONTS = CACHE / "phases"
KEYS = ["alpha", "gamma", "delta", "r_max", "L"]
STARTS = {"cooperative": (SERIES[0], "全体偏好合作"), "defective": (SERIES[1], "全体偏好背叛")}
GROUPS = ("plane", "edge", "wave_plane", "wave_edge", "wave_order", "wave_check", "other_planes")
TRACES = ((0.1, 5.07), (0.13, 5.07), (0.16, 5.055))
OPEN = 0.1      # a difference between the two starts above this counts as hysteresis


def log_delta(axis, values=(0.001, 0.01, 0.1, 1, 10)):
    axis.set_ticks(values, [f"{v:g}" for v in values])
    axis.set_ticks([], minor=True)


def load():
    rows, seen = [], set()
    for group in GROUPS:
        for job in transition.jobs(group):
            path = RUNS / f"{name_of(job)}.json"
            if path in seen or not path.exists():
                continue
            seen.add(path)
            rows.append({"group": group, **json.loads(path.read_text())})
    runs = pd.DataFrame(rows).drop(columns=["fc0", "states"])
    runs["regime"] = [classify(row) for row in runs.to_dict("records")]
    share = runs["cores"] / runs["cores_all"].where(runs["cores_all"] > 0)
    runs["core_share"] = share.where(~runs["regime"].isin(["plane", "synchronous"]))
    return runs


def at(runs, point, delta=None):
    keep = np.isclose(runs["alpha"], point.alpha) & np.isclose(runs["gamma"], point.gamma) & (runs["L"] == point.L)
    return runs[keep if delta is None else keep & np.isclose(runs["delta"], delta)]


def table(runs, value, start=None):
    part = runs if start is None else runs[runs["start"] == start]
    return part.pivot_table(index="delta", columns="r_max", values=value)


def hysteresis(runs):
    """Range of r_max in which the two starts end more than OPEN apart, and the largest gap."""
    rows = []
    for (alpha, gamma, side, delta), part in runs.groupby(["alpha", "gamma", "L", "delta"]):
        both = part.pivot_table(index="r_max", columns="start", values="cooperation_mean")
        if not set(BOTH) <= set(both.columns):
            continue
        both = both[list(BOTH)].dropna()
        if len(both) < 4:
            continue
        gap = both["cooperative"] - both["defective"]
        apart = gap[gap > OPEN]
        rises = {s: float((both[s].diff() / np.diff(both.index, prepend=np.nan)).max()) for s in BOTH}
        rows.append(dict(alpha=alpha, gamma=gamma, L=side, delta=delta, points=len(apart),
                         first=apart.index.min(), last=apart.index.max(), gap_max=gap.max(),
                         step_cooperative=both["cooperative"].diff().max(),
                         step_defective=both["defective"].diff().max(),
                         grid=float(np.median(np.diff(both.index))), slope=min(rises.values())))
    return pd.DataFrame(rows)


def fronts():
    rows = []
    for path in FRONTS.glob("front_0.1_0.9_*.json"):
        r = json.loads(path.read_text())
        size = np.array(r["size"])
        time = np.arange(1, len(size) + 1) * r["step"]
        speed = np.polyfit(time[5:], size[5:] / 2, 1)[0] * 1e5 if len(size) > 10 else np.nan
        rows.append(dict(delta=r["delta"], r_max=r["r_max"], high=r["high"], low=r["low"],
                         rounds=time[-1], speed=speed, fronts_max=max(r["fronts"])))
    return pd.DataFrame(rows).sort_values(["delta", "r_max"]).reset_index(drop=True)


def coexistence(speeds):
    """r_max at which the fitted front speed changes sign."""
    out = {}
    for delta, part in speeds.groupby("delta"):
        v, r = part["speed"].to_numpy(), part["r_max"].to_numpy()
        change = np.flatnonzero((v[:-1] < 0) & (v[1:] >= 0))
        if len(change):
            k = change[0]
            out[delta] = r[k] - v[k] * (r[k + 1] - r[k]) / (v[k + 1] - v[k])
    return out


def series_table():
    """Fluctuations of the lattice means in the second half of each run.

    settled is False when the two starts still differ by more than 0.1 in the mean environment: then the
    variance contains relaxation and is not a susceptibility. final is the cooperation of the last tenth.
    """
    rows, samples = [], {}
    for path in sorted(FRONTS.glob("series_*.npz")):
        _, alpha, gamma, delta, r_max, side, seed, start, rounds = path.stem.split("_")
        with np.load(path) as data:
            trace = data["trace"]
        late = trace[len(trace) // 2:].astype(float)
        env = late[:, 1]
        moment = env - env.mean()
        halves = np.array_split(env, 2)
        key = (float(alpha), float(gamma), float(delta), float(r_max), int(side))
        samples.setdefault(key, {})[start] = trace.astype(float)
        rows.append(dict(zip(KEYS, key), start=start, rounds=int(rounds), cooperation=late[:, 0].mean(),
                         environment=env.mean(), final=trace[-len(trace) // 10:, 0].mean(), variance=env.var(),
                         kurtosis=(moment ** 4).mean() / max(env.var() ** 2, 1e-30),
                         drift=halves[1].mean() - halves[0].mean()))
    table = pd.DataFrame(rows)
    spread = table.groupby(KEYS)["environment"].transform(lambda v: v.max() - v.min())
    table["settled"] = spread <= 0.1
    return table, samples


def lasting(fluctuations):
    """r_max range in which the two starts still differ after 4 million rounds on the L = 128 lattice."""
    part = fluctuations[np.isclose(fluctuations["alpha"], 0.1) & (fluctuations["L"] == 128)]
    rows = []
    for delta, one in part.groupby("delta"):
        final = one.pivot_table(index="r_max", columns="start", values="final")
        apart = final.index[(final["cooperative"] - final["defective"]) > OPEN]
        grid = float(np.median(np.diff(final.index)))
        rows.append(dict(delta=delta, first=apart.min() if len(apart) else np.nan,
                         last=apart.max() if len(apart) else np.nan,
                         width=apart.max() - apart.min() + grid if len(apart) else 0.0))
    return pd.DataFrame(rows)


def curves_figure(runs):
    show = (0.01, 0.1, 0.16, 0.2, 0.3, 1.0)
    figure, axes = plt.subplots(1, len(show), figsize=(15, 3.3), sharey=True, layout="constrained")
    for ax, delta in zip(axes, show):
        part = runs[np.isclose(runs["alpha"], 0.1) & np.isclose(runs["gamma"], 0.9) & np.isclose(runs["delta"], delta)]
        for start, (color, name) in STARTS.items():
            line = part[part["start"] == start].sort_values("L").drop_duplicates("r_max", keep="last")
            line = line.set_index("r_max")["cooperation_mean"].sort_index()
            ax.plot(line, color=color, marker="o", ms=3.5, lw=1.6, label=name)
        ax.set_title(f"δ = {delta:g}", fontsize=10)
        ax.set_xlabel("协同因子上限 r_max")
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("后期平均合作率")
    figure.legend(*axes[0].get_legend_handles_labels(), ncols=2, loc="outside upper center", title="初态")
    figure.savefig(OUT / "transition_curves.png")
    plt.close(figure)


def bands(ax, runs, point, color, fine=None):
    """Hysteresis range against delta, drawn with half a grid step on each side."""
    found = hysteresis(at(runs, point))
    if fine is not None:
        better = hysteresis(at(runs, fine))
        found = pd.concat([found[~found["delta"].round(6).isin(better["delta"].round(6))], better])
    found = found.sort_values("delta")
    for row in found[found["points"] > 0].itertuples():
        ax.plot([row.first - row.grid / 2, row.last + row.grid / 2], [row.delta] * 2, color=color, lw=5,
                solid_capstyle="butt", alpha=0.55)
    return found


def plane_figure(runs, speeds, long):
    speeds = speeds[speeds["delta"] < 0.15]      # beyond that the two phases are no longer distinct
    figure, axes = plt.subplots(1, 4, figsize=(17, 4.2), layout="constrained")
    fine = transition.replace(JUMP, L=100)
    found = bands(axes[0], runs, JUMP, SERIES[0], fine)
    meet = coexistence(speeds)
    axes[0].plot(list(meet.values()), list(meet), color=INK, marker="o", ms=5, lw=1.4, label="两相共存点（界面静止）")
    axes[0].plot([], [], color=SERIES[0], lw=5, alpha=0.55, label="60–240 万轮后两种初态不同")
    for row in long[long["width"] > 0].itertuples():
        half = (row.width - (row.last - row.first)) / 2
        axes[0].plot([row.first - half, row.last + half], [row.delta] * 2, color=SERIES[1], lw=5,
                     solid_capstyle="butt")
    axes[0].plot([], [], color=SERIES[1], lw=5, label="400 万轮后仍不同")
    axes[0].set_yscale("log")
    axes[0].set_ylim(7e-4, 6)
    log_delta(axes[0].yaxis, (0.001, 0.01, 0.1, 1))
    axes[0].set_xlim(4.2, 5.4)
    axes[0].set_xlabel("协同因子上限 r_max")
    axes[0].set_ylabel("环境步长 δ")
    axes[0].legend(loc="upper left")
    good = found[found["delta"] <= 1]
    axes[1].plot(good["delta"], np.where(good["points"] > 0, good["last"] - good["first"] + good["grid"], 0),
                 color=SERIES[0], marker="o", ms=5, lw=1.8)
    axes[1].plot(long["delta"], long["width"], color=SERIES[1], marker="o", ms=5, lw=1.8)
    axes[2].plot(good["delta"], good["gap_max"].clip(lower=0), color=SERIES[0], marker="o", ms=5, lw=1.8)
    for ax, name in ((axes[1], "滞后宽度（r_max）"), (axes[2], "两种初态合作率的最大差")):
        ax.set_xscale("log")
        log_delta(ax.xaxis, (0.001, 0.01, 0.1, 1))
        ax.set_xlabel("环境步长 δ")
        ax.set_ylabel(name)
    for color, (delta, part) in zip(["#0e3d7e", "#1b64be", "#338ced", "#f47230", "#00b894", "#6a4ce2", "#b8860b"],
                                    speeds[speeds["speed"] > -5].groupby("delta")):
        axes[3].plot(part["r_max"], part["speed"], color=color, marker="o", ms=4, lw=1.5, label=f"δ = {delta:g}")
    axes[3].axhline(0, color=MUTED, lw=0.8)
    axes[3].set_xlabel("协同因子上限 r_max")
    axes[3].set_ylabel("界面速度（格 / 10 万轮），正：合作相扩张")
    axes[3].legend()
    figure.savefig(OUT / "transition_hysteresis.png")
    plt.close(figure)


def boundary(row, level):
    """First r_max from which on the row stays at or above level, interpolated."""
    x, y = row.index.to_numpy(float), row.fillna(0).to_numpy(float)
    below = np.flatnonzero(y < level)
    if not len(below):
        return x[0]
    k = below[-1]
    return np.nan if k == len(x) - 1 else x[k] + (level - y[k]) * (x[k + 1] - x[k]) / (y[k + 1] - y[k])


def order_runs(runs):
    """The plane of transition.py wave_order: L = 100, defective start."""
    part, grid = at(runs, WAVE), transition.jobs("wave_order")
    return part[(part["start"] == "defective") & part["delta"].isin({j[0].delta for j in grid})
                & part["r_max"].isin({j[0].r_max for j in grid})]


def order_table(runs):
    part = order_runs(runs)
    rows = []
    for delta, one in part.groupby("delta"):
        one = one.set_index("r_max").sort_index()
        slope = one["cooperation_mean"].diff() / np.diff(one.index, prepend=np.nan)
        top = slope.idxmax()
        before = one.index[one.index.get_loc(top) - 1]
        share = one["core_share"].copy()
        # plane or synchronous end states carry no information on cores
        share = share[~one["regime"].isin(["plane", "synchronous"])]
        rows.append(dict(delta=delta, cooperation=(top + before) / 2, slope=slope.max(),
                         rhythm=boundary(one["rhythm"], 0.3), spiral=boundary(share, 0.5)))
    return pd.DataFrame(rows)


def order_figure(runs):
    part = order_runs(runs)
    order = order_table(runs)
    figure, axes = plt.subplots(1, 4, figsize=(16, 4.2), layout="constrained")
    for ax, value, title in zip(axes, ("cooperation_mean", "rhythm", "core_share"),
                                ("平均合作率", "局部节律强度", "长寿核占全部奇点")):
        values = table(part, value).reindex(
            index=sorted(part["delta"].unique()), columns=sorted(part["r_max"].unique()))
        if value == "core_share":
            values = values.fillna(0)
            for row in part[part["regime"].isin(["plane", "synchronous"])].itertuples():
                values.loc[row.delta, row.r_max] = np.nan
        image = ax.pcolormesh(np.arange(values.shape[1] + 1), np.arange(values.shape[0] + 1), values, cmap=BLUES,
                              vmin=0, vmax=1, edgecolors="white", linewidth=0.5)
        ax.set_xticks(np.arange(values.shape[1]) + 0.5, [f"{v:g}" for v in values.columns], rotation=90, fontsize=7)
        ax.set_yticks(np.arange(values.shape[0]) + 0.5, [f"{v:g}" for v in values.index], fontsize=7)
        ax.grid(False)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("协同因子上限 r_max")
    axes[0].set_ylabel("环境步长 δ")
    figure.colorbar(image, ax=axes[2], shrink=0.8)
    for color, column, name in ((SERIES[0], "cooperation", "合作率上升最快处"), (SERIES[2], "rhythm", "局部节律出现"),
                                (SERIES[1], "spiral", "长寿核占一半以上")):
        shown = order[order["delta"] <= 1]
        axes[3].plot(shown[column], shown["delta"], color=color, marker="o", ms=5, lw=1.8, label=name)
    axes[3].set_yscale("log")
    log_delta(axes[3].yaxis)
    axes[3].set_xscale("log")
    axes[3].set_xticks([4.5, 5, 6, 8, 12], ["4.5", "5", "6", "8", "12"])
    axes[3].minorticks_off()
    axes[3].set_xlabel("协同因子上限 r_max")
    axes[3].set_ylabel("环境步长 δ")
    axes[3].set_title("三条边界", fontsize=10)
    axes[3].legend(loc="lower right")
    figure.savefig(OUT / "transition_order.png")
    plt.close(figure)


def sizes_figure(fluctuations, samples):
    """Largest settled fluctuation against L, and the course of both starts on the largest lattice."""
    settled = fluctuations[fluctuations["settled"]]
    peaks = (settled.assign(scaled=settled["variance"] * settled["L"] ** 2)
             .groupby(KEYS)["scaled"].mean().reset_index())
    top = peaks.loc[peaks.groupby(["alpha", "delta", "L"])["scaled"].idxmax()]
    figure, axes = plt.subplots(1, 5, figsize=(17, 3.8), layout="constrained")
    shades = ["#0e3d7e", "#338ced", "#f47230", "#00b894", "#6a4ce2"]
    for ax, alpha, deltas, name in ((axes[0], 0.1, (0.2, 0.25, 0.3, 0.4), "α = 0.1, γ = 0.9"),
                                    (axes[1], 0.5, (0.05, 0.08), "α = 0.5, γ = 0.996")):
        for color, delta in zip(shades, deltas):
            part = top[np.isclose(top["alpha"], alpha) & np.isclose(top["delta"], delta)]
            ax.plot(part["L"], part["scaled"], color=color, marker="o", ms=5, lw=1.8, label=f"δ = {delta:g}")
        ax.set_xscale("log")
        ax.set_xticks([32, 64, 128], ["32", "64", "128"])
        ax.set_xlim(28, 146)
        ax.minorticks_off()
        ax.set_ylim(0, None)
        ax.set_xlabel("边长 L")
        ax.set_title(name, fontsize=10)
        ax.legend()
    axes[0].set_ylabel("平均环境的最大涨落（方差 × L²）")
    for ax, (delta, r_max) in zip(axes[2:], TRACES):
        for start, (color, name) in STARTS.items():
            trace = samples.get((0.1, 0.9, delta, r_max, 128), {}).get(start)
            if trace is not None:
                means = trace[:len(trace) // 100 * 100, 1].reshape(-1, 100).mean(1)
                ax.plot((np.arange(len(means)) + 0.5) * 0.02, means, color=color, lw=1.5, label=name)
        ax.set_ylim(0, 1)
        ax.set_title(f"δ = {delta:g}，r_max = {r_max:g}，L = 128", fontsize=10)
        ax.set_xlabel("轮次（百万）")
    axes[2].set_ylabel("平均环境")
    axes[2].legend()
    figure.savefig(OUT / "transition_sizes.png")
    plt.close(figure)
    return top


def main():
    runs, speeds = load(), fronts()
    fluctuations, samples = series_table()
    fluctuations.round(6).to_csv(OUT / "transition_fluctuations.csv", index=False)
    print(sizes_figure(fluctuations, samples).round(3).to_string())
    runs.round(6).to_csv(OUT / "transition_runs.csv", index=False)
    speeds.round(5).to_csv(OUT / "transition_fronts.csv", index=False)
    print(hysteresis(runs).round(3).to_string())
    print(coexistence(speeds))
    print(lasting(fluctuations).round(3).to_string())
    print(order_table(runs).round(3).to_string())
    curves_figure(runs)
    plane_figure(runs, speeds, lasting(fluctuations))
    order_figure(runs)


if __name__ == "__main__":
    main()
