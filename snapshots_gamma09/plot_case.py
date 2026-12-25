"""Plot specified snapshots and a high–trough–recovery sequence from one PGG run."""

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.ticker import FuncFormatter, MaxNLocator, MultipleLocator, PercentFormatter
import numpy as np
from scipy.signal import detrend, find_peaks, welch


HERE = Path(__file__).resolve().parent
BLOCK = 250
LATE_START = 1_000_000
COOP = "#1C6590"
DEFECT = "#D28B43"
ENVIRONMENT = "#408C71"
PHASE_COLORS = [COOP, "#BF5C34", "#327E68"]
PHASE_MARKERS = ["o", "D", "s"]
ACTION_COLORS = ListedColormap([DEFECT, COOP])
ACTION_BOUNDS = BoundaryNorm([-0.5, 0.5, 1.5], ACTION_COLORS.N)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 9,
    "axes.linewidth": 0.65,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "legend.frameon": False,
    "pdf.fonttype": 42,
})


def read_phases(data, block_times, block_coop, candidate_file):
    """Choose the lowest sampled late frame and nearby sustained high-cooperation frames."""
    filename = HERE / "phase_snapshots.npz"
    if candidate_file is None:
        with np.load(filename, allow_pickle=False) as phases:
            return tuple(phases[key] for key in ("times", "action", "env"))

    fc = data["fc"]
    late = np.flatnonzero(block_times > LATE_START)
    trough = late[np.argmin(fc[block_times[late] - 1])]

    # Require four high 250-round blocks and a high instantaneous cooperation rate.
    high = (block_coop >= 0.99).astype(np.int32)
    high = np.r_[np.zeros(3, dtype=bool), np.convolve(high, np.ones(4), mode="valid") == 4]
    high &= fc[block_times - 1] >= 0.99
    before = np.flatnonzero(high[:trough])[-1]
    after = trough + 1 + np.flatnonzero(high[trough + 1:])[0]
    times = block_times[[before, trough, after]]

    with np.load(candidate_file, allow_pickle=False) as maps:
        saved = maps["times"]
        indices = np.searchsorted(saved, times)
        np.testing.assert_array_equal(saved[indices], times)
        actions = maps["action"][indices]
        environment = maps["env"][indices]
    np.savez_compressed(filename, times=times, action=actions, env=environment)
    return times, actions, environment


def check_maps(times, actions, environment, data):
    np.testing.assert_allclose(actions.mean(axis=1), data["fc"][times-1], atol=1e-13, rtol=0)
    np.testing.assert_allclose(environment.mean(axis=1), data["env_time"][times-1], atol=1e-12, rtol=0)


def map_panels(figure, grid, times, actions, environment, side, labels=None, deficit=False):
    count = len(times)
    axes = np.array([[figure.add_subplot(grid[row, column]) for column in range(count)]
                     for row in range(2)])
    if deficit:
        values = 1 - environment
        upper = max(0.05, 0.05 * math.ceil(values.max() / 0.05))
        palette = "YlOrRd"
    else:
        values, upper, palette = environment, 1.0, "viridis"

    for column, step in enumerate(times):
        a, b = axes[:, column]
        strategy_image = a.imshow(
            actions[column].reshape(side, side), cmap=ACTION_COLORS, norm=ACTION_BOUNDS,
            origin="upper", interpolation="nearest",
        )
        environment_image = b.imshow(
            values[column].reshape(side, side), cmap=palette, vmin=0, vmax=upper,
            origin="upper", interpolation="nearest",
        )
        fraction = actions[column].mean()
        title = f"t = {step:,}\nCooperation {fraction:.2%}"
        if labels is not None:
            title = labels[column] + "\n" + title
        a.set_title(title, loc="center", pad=5)
        for axis in (a, b):
            axis.set(xticks=[], yticks=[], aspect="equal")
            for spine in axis.spines.values():
                spine.set_visible(True)
                spine.set_color("#333333")

    axes[0, 0].set_ylabel("Action")
    axes[1, 0].set_ylabel("Environmental deficit" if deficit else "Local environment")
    key = figure.colorbar(strategy_image, ax=axes[0].tolist(), ticks=[0, 1],
                          fraction=0.034, pad=0.018)
    key.set_ticklabels(["Defect", "Cooperate"])
    key = figure.colorbar(environment_image, ax=axes[1].tolist(),
                          ticks=np.linspace(0, upper, 3 if deficit else 5),
                          fraction=0.034, pad=0.018)
    key.set_label(r"$1-n_i$" if deficit else r"$n_i$")
    return axes


def save_figure(figure, axes, stem, qa_dir):
    if qa_dir is not None:
        from audit_panel_alignment import require_matplotlib_panel_alignment
        require_matplotlib_panel_alignment(
            figure, axes=axes.ravel().tolist(), strict=True,
            json_out=qa_dir / f"{stem}.alignment.json",
        )
    figure.savefig(HERE / f"{stem}.pdf", dpi=300, facecolor="white")
    figure.savefig(HERE / f"{stem}.png", dpi=300, facecolor="white")
    plt.close(figure)


def specified_snapshots(data, parameters, qa_dir):
    times, actions, env = (data[key] for key in ("snapshot_times", "action_snapshots", "env_snapshots"))
    count = len(times)
    figure = plt.figure(figsize=(10.45, 4.4), layout="constrained")
    axes = map_panels(figure, figure.add_gridspec(2, count), times, actions, env, parameters["L"])
    figure.suptitle(
        r"Specified snapshot rounds  |  $100\times100$  |  $\alpha=0.1,\ \gamma=0.9$"
        r"  |  $r_{\min}=4,\ r_{\max}=8$", fontsize=11, weight="bold"
    )
    save_figure(figure, axes, "specified_snapshots", qa_dir)


def phase_figure(data, parameters, block_times, block_coop, block_env, phases, qa_dir):
    times, actions, environment = phases
    names = ["High cooperation", "Trough", "Recovery"]
    fc, env_time = data["fc"], data["env_time"]
    before, _, after = times
    left = max(1, int(before - 1_000))
    right = min(len(fc), int(after + 1_000))
    block_centers = (block_times - (BLOCK - 1) / 2) / 1_000_000

    figure = plt.figure(figsize=(8.3, 7.8), layout="constrained")
    grid = figure.add_gridspec(3, 1, height_ratios=[1.07, 1.36, 3.5])
    full = figure.add_subplot(grid[0])
    zoom = figure.add_subplot(grid[1])
    full.axvspan(left / 1e6, right / 1e6, color="#E9CAA6", alpha=0.75, lw=0)
    full.plot(block_centers, block_coop, color=COOP, lw=0.8, label="250-round cooperation")
    full.plot(block_centers, block_env, color=ENVIRONMENT, lw=0.9, label="Mean environment")
    requested = data["snapshot_times"]
    full.scatter(requested / 1e6, fc[requested - 1], marker="o", s=13,
                 edgecolor=COOP, facecolor="white", lw=0.7, zorder=4, clip_on=False,
                 label="Specified snapshots")
    full.set(ylabel="Fraction", xlim=(0, len(fc) / 1e6), ylim=(0.45, 1.06))
    full.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    full.xaxis.set_major_locator(MaxNLocator(7))
    full.set_xlabel("Round (millions)")
    full.legend(loc="lower right", bbox_to_anchor=(1, 1.014), borderaxespad=0,
                ncol=3, fontsize=8, columnspacing=1.15)

    step = np.arange(left, right + 1)
    window = (block_centers >= left / 1e6) & (block_centers <= right / 1e6)
    zoom.plot(step / 1e6, fc[step - 1], color=COOP, lw=0.65, alpha=0.44, label="Single-round cooperation")
    zoom.plot(block_centers[window], block_coop[window], color=COOP, lw=1, label="250-round mean")
    zoom.plot(step / 1e6, env_time[step - 1], color=ENVIRONMENT, lw=0.75, label="Mean environment")
    for t, color, marker in zip(times, PHASE_COLORS, PHASE_MARKERS):
        zoom.axvline(t / 1e6, color=color, lw=0.75, linestyle=":", alpha=0.8)
        zoom.scatter(t / 1e6, fc[t - 1], color=color, marker=marker, s=27,
                     edgecolor="white", lw=0.6, zorder=6)
    zoom.set(ylabel="Fraction",
             xlim=(left / 1e6, right / 1e6), ylim=(max(0, fc[left-1:right].min() - 0.045), 1.025))
    zoom.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    zoom.xaxis.set_major_locator(MultipleLocator(0.002))
    zoom.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.3f}"))
    zoom.set_xlabel("Round (millions)")
    zoom.legend(loc="lower right", bbox_to_anchor=(1, 1.014), borderaxespad=0,
                fontsize=8, ncol=3, columnspacing=1.05)

    for ax, title in ((full, "a  Full trajectory"), (zoom, "b  Late drop and recovery")):
        ax.set_title(title, loc="left", weight="bold", pad=5)
        ax.grid(axis="y", color="#E7EBEF", lw=0.55, zorder=0)
        ax.tick_params(length=3)
    maps = map_panels(
        figure, grid[2].subgridspec(2, 3), times, actions, environment,
        parameters["L"], labels=names, deficit=True,
    )
    for ax, color in zip(maps[0], PHASE_COLORS):
        ax.title.set_color(color)
        ax.title.set_weight("semibold")

    save_figure(figure, maps, "cooperation_phases", qa_dir)


def summarize(data, times, block_coop, block_env, phase_times):
    late = times > LATE_START
    late_coop = block_coop[late]
    positions = times[late]
    peaks, _ = find_peaks(-late_coop, prominence=0.10, distance=2_000 // BLOCK)
    gaps = np.diff(positions[peaks])
    windows = block_coop[-1_920:].reshape(3, -1)
    de = detrend(windows, axis=1, type="linear")
    frequencies, power = welch(de, fs=1 / BLOCK, axis=1, nperseg=windows.shape[1], detrend=False)
    band = np.arange(3, windows.shape[1]//4)
    peaks_by_window = band[np.argmax(power[:, band], axis=1)]
    fractions = power[np.arange(3), peaks_by_window] / power[:, band].sum(axis=1)

    # Reuse the prior atlas thresholds for checking late-window means and spreads.
    metrics = np.column_stack([
        block_coop, block_env,
        data["s0_frac"].reshape(-1, BLOCK).mean(axis=1),
        data["s2_frac"].reshape(-1, BLOCK).mean(axis=1),
    ])[-1_920:].reshape(3, 640, 4)
    drift = np.ptp(metrics.mean(axis=1), axis=0)
    q10, q90 = np.quantile(metrics, [0.10, 0.90], axis=1)
    spread_change = np.ptp(q90-q10, axis=0)
    stationary_windows = (
        (drift <= [0.01, 0.02, 0.025, 0.025]).all()
        and (spread_change <= [0.03, 0.04, 0.05, 0.05]).all()
    )

    raw_fc, raw_n = data["fc"][LATE_START:], data["env_time"][LATE_START:]
    summary = {
        "late_window": [LATE_START+1, int(times[-1])],
        "block_length": BLOCK,
        "one_round_fc_range": [float(raw_fc.min()), float(raw_fc.max())],
        "block_fc_range": [float(late_coop.min()), float(late_coop.max())],
        "block_fc_p05_p95": np.quantile(late_coop, [.05, .95]).tolist(),
        "one_round_env_range": [float(raw_n.min()), float(raw_n.max())],
        "dips_prominence_ge_10_percentage_points": int(len(peaks)),
        "dip_spacing_q25_median_q75": np.quantile(gaps, [.25, .5, .75]).tolist(),
        "spectrum_peak_periods": (1 / frequencies[peaks_by_window]).tolist(),
        "spectrum_peak_power_fractions": fractions.tolist(),
        "three_late_window_rounds_each": 160_000,
        "three_late_window_fc_means": windows.mean(axis=1).tolist(),
        "three_late_window_diagnostics_pass": bool(stationary_windows),
        "final_20000_fc_mean": float(data["fc"][-20_000:].mean()),
        "final_20000_env_mean": float(data["env_time"][-20_000:].mean()),
        "specified_frames": [
            [int(t), float(data["fc"][t-1]), float(data["env_time"][t-1])]
            for t in data["snapshot_times"]
        ],
        "phase_frames": [
            [int(t), float(data["fc"][t-1]), float(data["env_time"][t-1])]
            for t in phase_times
        ],
    }
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path)
    parser.add_argument("--qa-dir", type=Path)
    args = parser.parse_args()
    if args.qa_dir is not None:
        args.qa_dir.mkdir(parents=True, exist_ok=True)

    with np.load(HERE / "trajectory.npz", allow_pickle=False) as saved:
        data = {key: saved[key] for key in saved.files}
    parameters = json.loads(data["parameters"].item())
    block_times = np.arange(BLOCK, len(data["fc"]) + 1, BLOCK)
    block_coop = data["fc"].reshape(-1, BLOCK).mean(axis=1)
    block_env = data["env_time"].reshape(-1, BLOCK).mean(axis=1)
    phases = read_phases(data, block_times, block_coop, args.candidates)
    check_maps(data["snapshot_times"], data["action_snapshots"], data["env_snapshots"], data)
    check_maps(*phases, data)
    specified_snapshots(data, parameters, args.qa_dir)
    phase_figure(data, parameters, block_times, block_coop, block_env, phases, args.qa_dir)
    summarize(data, block_times, block_coop, block_env, phases[0])


if __name__ == "__main__":
    main()
