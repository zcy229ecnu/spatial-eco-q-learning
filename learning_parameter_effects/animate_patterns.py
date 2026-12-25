"""Replay the alpha=0.5, gamma=0.996 scan and animate its spatial patterns."""

import argparse
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
from matplotlib.animation import FFMpegWriter
from matplotlib.colors import ListedColormap, PowerNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, PercentFormatter
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import find_peaks

from scan import (
    BASE_ROUNDS, BLOCK, COST, DELTA, DIFFUSION, EPSILON, HERE, R_MAX, R_MIN,
    SIDE, THETA, init_neighbor, initial, path_for, reference_advance, seed_numba,
)


ALPHA, GAMMA, SEED = 0.5, 0.996, 2026
FPS, FRAME_COUNT, OVERVIEW_FRAMES = 30, 150, 31
STEM = "alpha0p5_gamma0p996_patterns_5s"
FRAME_PATH = HERE / f"{STEM}_frames.npz"
PAPER, INK, MUTED = "#f9fbfc", "#183044", "#526675"
COOP, DEFECT = "#216c98", "#df8c38"
GRID = "#e1e9ee"


def choose_rounds(trace):
    f_c = trace[:, 0]
    end = len(f_c) * BLOCK
    valleys, _ = find_peaks(-f_c[-120_000 // BLOCK:], prominence=0.30, distance=1_000 // BLOCK)
    valley_rounds = end - 120_000 + (valleys + 1) * BLOCK - BLOCK // 2
    valley_rounds = valley_rounds[valley_rounds < end - 400][-2:]
    if len(valley_rounds) != 2:
        raise ValueError("The late interval must contain two complete drops and recoveries.")
    start = int(valley_rounds[0] - np.diff(valley_rounds)[0] / 2)
    initial_hold = 6
    overview = np.r_[np.zeros(initial_hold, dtype=np.int64), np.rint(np.geomspace(
        1, start - 1, OVERVIEW_FRAMES - initial_hold
    )).astype(np.int64)]

    # Slow the playback around each trough so that the spatial change is visible.
    late = np.arange(start, end + 1)
    weights = np.ones(len(late))
    for trough in valley_rounds:
        weights += 4.5 * np.exp(-0.5 * ((late - trough - 30) / 210) ** 2)
    playback = np.cumsum(weights)
    detail = np.rint(np.interp(
        np.linspace(playback[0], playback[-1], FRAME_COUNT - OVERVIEW_FRAMES), playback, late
    )).astype(np.int64)
    rounds = np.r_[overview, detail]
    assert len(rounds) == FRAME_COUNT and (np.diff(rounds) >= 0).all()
    return rounds, valley_rounds


def replay():
    with np.load(path_for(ALPHA, GAMMA), allow_pickle=False) as saved:
        index, = np.flatnonzero(saved["seeds"] == SEED)
        trace = saved["trace"][index]
        end = int(saved["rounds"])
        assert end == 2 * BASE_ROUNDS and int(saved["block"]) == BLOCK
        expected = [saved[key][index] for key in ("q", "action", "state", "env")]
    rounds, valleys = choose_rounds(trace)
    times, mapping = np.unique(rounds, return_inverse=True)
    neighbors = init_neighbor(SIDE * SIDE, SIDE)
    data = initial(neighbors, SEED)
    action = np.empty((len(times), SIDE * SIDE), dtype=np.uint8)
    env = np.empty_like(action, dtype=np.float64)
    marks = np.empty((len(times), 2), dtype=np.float64)
    action[0], env[0] = data[1], data[3]
    marks[0] = action[0].mean(), env[0].mean()
    assert marks[0, 0] == 0.5
    detail_start = int(rounds[OVERVIEW_FRAMES])
    print(f"Replay seed {SEED} and capture rounds {detail_start:,} to {end:,}.", flush=True)

    for start, stop in ((0, BASE_ROUNDS), (BASE_ROUNDS, end)):
        selected = np.flatnonzero((times > start) & (times <= stop))
        local_times = times[selected] - start
        seed_numba(SEED + 50_000 + start)
        fc, _, _, mean_env, actions, environments = reference_advance(
            *data, neighbors, GAMMA, THETA, DELTA, DIFFUSION, EPSILON, ALPHA,
            R_MIN, R_MAX, COST, stop - start, local_times,
        )
        region = trace[start // BLOCK:stop // BLOCK]
        np.testing.assert_allclose(fc.reshape(-1, BLOCK).mean(axis=1), region[:, 0], atol=1e-15, rtol=0)
        np.testing.assert_allclose(mean_env.reshape(-1, BLOCK).mean(axis=1), region[:, 1], atol=1e-12, rtol=0)
        action[selected], env[selected] = actions, environments
        marks[selected, 0], marks[selected, 1] = fc[local_times - 1], mean_env[local_times - 1]
        print(f"Verified scan through round {stop:,}.", flush=True)

    for replayed, checkpoint in zip(data, expected):
        np.testing.assert_array_equal(replayed, checkpoint)
    np.testing.assert_array_equal(action.mean(axis=1), marks[:, 0])
    np.testing.assert_allclose(env.mean(axis=1), marks[:, 1], atol=1e-12, rtol=0)
    frames = {
        "rounds": rounds, "action": action[mapping], "environment": env[mapping],
        "metrics": marks[mapping], "trace": trace, "valleys": valleys,
        "alpha": ALPHA, "gamma": GAMMA, "seed": SEED, "fps": FPS,
    }
    np.savez_compressed(FRAME_PATH, **frames)
    return frames


def render(frames, ffmpeg, review_dir):
    if ffmpeg:
        mpl.rcParams["animation.ffmpeg_path"] = str(ffmpeg)
    elif not FFMpegWriter.isAvailable():
        from imageio_ffmpeg import get_ffmpeg_exe
        mpl.rcParams["animation.ffmpeg_path"] = get_ffmpeg_exe()

    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "PingFang SC", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#b4c1cb",
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "font.size": 10.5,
    })
    rounds, actions, environment = (frames[key] for key in ("rounds", "action", "environment"))
    block_means = frames["trace"][:, 0]
    block_centers = np.arange(len(block_means)) * BLOCK + (BLOCK + 1) / 2
    detail_start, end = int(rounds[OVERVIEW_FRAMES]), int(rounds[-1])
    late = (block_centers >= detail_start) & (block_centers <= end)

    figure = plt.figure(figsize=(12.8, 7.2), dpi=125, facecolor=PAPER)
    figure.text(0.064, 0.958, "合作振荡中的空间斑图", va="top", color=INK, fontsize=21, weight="bold")
    figure.text(0.065, 0.896,
                r"$\alpha=0.5$    $\gamma=0.996$    $50\times50$ 格点    "
                r"$\theta=1$    $\delta=0.1$    $r_{\min}=4$    $r_{\max}=8$",
                va="top", color=MUTED, fontsize=10.5)
    clock = figure.text(0.94, 0.956, "", ha="right", va="top", color=INK, fontsize=19, weight="bold")
    metrics = figure.text(0.94, 0.896, "", ha="right", va="top", color=MUTED, fontsize=10.4)

    y, h = 0.338, 0.465
    width = h * 7.2 / 12.8
    left, right = 0.151, 0.560
    spatial = [figure.add_axes([x, y, width, h]) for x in (left, right)]
    action_art = spatial[0].imshow(
        actions[0].reshape(SIDE, SIDE), cmap=ListedColormap([DEFECT, COOP]),
        vmin=0, vmax=1, interpolation="nearest",
    )
    env_art = spatial[1].imshow(
        1 - environment[0].reshape(SIDE, SIDE), cmap="YlOrRd",
        norm=PowerNorm(0.5, vmin=0, vmax=1), interpolation="nearest",
    )
    for ax, title in zip(spatial, ("合作与背叛", r"局部环境损失 $1-n_i$")):
        ax.set(xticks=[], yticks=[], aspect="equal")
        ax.set_title(title, color=INK, fontsize=12.5, weight="bold", pad=7)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.65)
    figure.legend(
        handles=[Line2D([], [], marker="s", linestyle="none", color=color, label=label, markersize=7)
                 for color, label in ((COOP, "合作"), (DEFECT, "背叛"))],
        ncols=2, frameon=False, fontsize=10, loc="upper center",
        bbox_to_anchor=(left + width / 2, y - 0.002), handlelength=1.0, columnspacing=1.8,
    )
    key_ax = figure.add_axes([right + width + 0.014, y, 0.012, h])
    key = figure.colorbar(env_art, cax=key_ax, ticks=[0, 0.01, 0.05, 0.10, 0.25, 0.50, 1])
    key.ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    key.ax.tick_params(length=2.5, labelsize=9)
    key.outline.set_linewidth(0.55)
    figure.text(right + width / 2, y - 0.016, "固定平方根色标", ha="center", va="top", fontsize=9.3, color=MUTED)

    history = figure.add_axes([0.094, 0.081, 0.846, 0.177], facecolor="white")
    history.set_ylabel("合作率", labelpad=7)
    history.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    history.tick_params(length=2.7, pad=2.5, labelsize=9)
    history.grid(axis="y", color=GRID, linewidth=0.75)
    line, = history.plot([], [], color="#89b2ca", linewidth=1)
    past, = history.plot([], [], color=COOP, linewidth=1.25)
    cursor = history.axvline(0, color=DEFECT, linewidth=1.0, linestyle=":")
    dot, = history.plot([], [], "o", color=DEFECT, markersize=5.5,
                        markeredgecolor="white", markeredgewidth=0.75, clip_on=False)
    stage = figure.text(0.094, 0.273, "演化全程 · 对数快放", va="bottom", color=INK, fontsize=10.7, weight="bold")
    figure.text(0.94, 0.273, "曲线为 50 轮均值    圆点为当轮", ha="right", va="bottom", color=MUTED, fontsize=9.2)

    x = np.log10(1 + block_centers)
    history.set(xlim=(0, np.log10(1 + end)), ylim=(0.45, 1.02), xlabel="轮次（对数间距）")
    history.set_xticks(np.log10(1 + np.array([0, 10, 1000, 100000, 1000000])),
                       ["0", "10", "1,000", "100,000", "1,000,000"])
    history.set_yticks([0.5, 0.75, 1.0])
    means = block_means
    line.set_data(x, means)

    if review_dir is not None:
        review_dir.mkdir(parents=True, exist_ok=True)
    inspect = {0, OVERVIEW_FRAMES, FRAME_COUNT - 1}
    inspect.update(int(np.argmin(np.abs(rounds - t))) for t in frames["valleys"])
    output = HERE / f"{STEM}.mp4"
    temporary = HERE / f"{STEM}.encoding.mp4"
    writer = FFMpegWriter(
        fps=FPS, codec="libx264", metadata={"title": "Spatial PGG, alpha 0.5, gamma 0.996, seed 2026"},
        extra_args=["-pix_fmt", "yuv420p", "-crf", "18", "-preset", "medium", "-movflags", "+faststart"],
    )
    with writer.saving(figure, str(temporary), dpi=125):
        for index, step in enumerate(rounds):
            zoom = index >= OVERVIEW_FRAMES
            if index == OVERVIEW_FRAMES:
                x = block_centers[late]
                means = block_means[late]
                line.set_data(x, means)
                history.set(xlim=(detail_start, end), ylim=(0.48, 1.02), xlabel="轮次")
                history.xaxis.set_major_locator(FixedLocator(np.arange(1_796_000, end + 1, 1_000)))
                history.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
                history.set_yticks([0.5, 0.75, 1.0])
                stage.set_text("后期振荡 · 低谷慢放")
            action_art.set_data(actions[index].reshape(SIDE, SIDE))
            env_art.set_data(1 - environment[index].reshape(SIDE, SIDE))
            f_c, mean_n = frames["metrics"][index]
            clock.set_text(f"第 {step:,} 轮")
            metrics.set_text(f"合作率 {f_c:.2%}    平均环境 {mean_n:.4f}")
            point = step if zoom else np.log10(1 + step)
            until = np.searchsorted(x, point, side="right")
            past.set_data(x[:until], means[:until])
            cursor.set_xdata([point, point])
            dot.set_data([point], [f_c])
            writer.grab_frame(facecolor=PAPER)
            if review_dir is not None and index in inspect:
                figure.savefig(review_dir / f"frame_{index:03d}.png", dpi=100)
    plt.close(figure)
    temporary.replace(output)
    print(f"{FRAME_COUNT} frames at {FPS} fps, {FRAME_COUNT / FPS:.2f} seconds.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ffmpeg", type=Path)
    parser.add_argument("--review-dir", type=Path)
    parser.add_argument("--cached", action="store_true", help="Render again from the verified frame archive.")
    args = parser.parse_args()
    if args.cached:
        with np.load(FRAME_PATH, allow_pickle=False) as saved:
            frames = dict(saved)
    else:
        frames = replay()
    render(frames, args.ffmpeg, args.review_dir)


if __name__ == "__main__":
    main()
