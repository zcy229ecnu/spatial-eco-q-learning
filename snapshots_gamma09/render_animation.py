"""Render the archived PGG trajectory as a five-second MP4."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from matplotlib.colors import BoundaryNorm, ListedColormap, PowerNorm
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, PercentFormatter
import numpy as np


HERE = Path(__file__).resolve().parent
FPS = 30
FRAME_COUNT = 150
DETAIL_FRAME = 95
BLOCK = 250
BLUE = "#1C6590"
ORANGE = "#D28B43"
INK = "#153047"
SUBTLE = "#526576"
PAPER = "#F9FBFC"


def select_rounds(data, phase_times, saved_times):
    fc = data["fc"]
    sampled_cooperation = fc[saved_times - 1]
    high, trough, recovery = phase_times
    detail_start = int(high - 1_000)

    # Leave visible time for initialization and use real trough snapshots in the overview.
    rise = np.round(45_000 * np.linspace(0, 1, 15, endpoint=False) ** 1.35 / BLOCK)
    rise = rise.astype(np.int64) * BLOCK
    overview = []
    edges = np.linspace(45_000, detail_start, 11)
    for left, right in zip(edges[:-1], edges[1:]):
        lo, hi = np.searchsorted(saved_times, [left, right], side="left")
        pool = np.arange(lo+8, hi-8)
        low = pool[np.argmin(sampled_cooperation[pool])]
        positions = [lo, (lo + low) // 2, low-2, low, low, low+1, low+8, hi-1]
        overview.extend(saved_times[positions].tolist())

    # The final drop and recovery get longer display times. All maps use recorded rounds.
    late_frames = np.arange(FRAME_COUNT - DETAIL_FRAME)
    anchor_frames = [0, 7, 10, 16, 24, 32, 45, 49, 54]
    anchor_rounds = [detail_start, high, high, trough, trough, trough + 750,
                     recovery, len(fc), len(fc)]
    detail = (np.round(np.interp(late_frames, anchor_frames, anchor_rounds) / BLOCK)
              .astype(np.int64) * BLOCK)
    rounds = np.r_[rise, overview, detail].astype(np.int64)
    assert len(rounds) == FRAME_COUNT
    assert rounds[0] == 0 and rounds[-1] == len(fc) and (np.diff(rounds) >= 0).all()
    assert set(phase_times) <= set(rounds)
    return rounds


def archive_frames(data, parameters, candidates):
    store_path = HERE / "animation_frames.npz"
    if candidates is None:
        with np.load(store_path, allow_pickle=False) as saved:
            return saved["rounds"], saved["actions"], saved["env"]

    with np.load(HERE / "phase_snapshots.npz", allow_pickle=False) as phase_data:
        phase_times = phase_data["times"]
    with np.load(candidates, allow_pickle=False) as saved:
        saved_times = saved["times"]
        rounds = select_rounds(data, phase_times, saved_times)
        positive = rounds > 0
        indices = np.searchsorted(saved_times, rounds[positive])
        np.testing.assert_array_equal(saved_times[indices], rounds[positive])
        actions = np.empty((len(rounds), parameters["N"]), dtype=np.uint8)
        env = np.empty_like(actions, dtype=np.float64)
        actions[positive] = saved["action"][indices]
        env[positive] = saved["env"][indices]

    # Reconstruct round zero with the same initialization streams as the archived run.
    seed = parameters["seed"]
    coop0 = int(parameters["fc0"] * parameters["N"] + 0.5)
    initial_cooperators = np.random.default_rng(seed).permutation(parameters["N"])[:coop0]
    actions[~positive] = 0
    for k in np.flatnonzero(~positive):
        actions[k, initial_cooperators] = 1
    env[~positive] = np.random.default_rng(seed).random(parameters["N"])
    np.testing.assert_allclose(actions[positive].mean(axis=1), data["fc"][rounds[positive]-1],
                               atol=1e-13, rtol=0)
    np.testing.assert_allclose(env[positive].mean(axis=1), data["env_time"][rounds[positive]-1],
                               atol=1e-12, rtol=0)
    np.savez_compressed(store_path, rounds=rounds, actions=actions, env=env,
                        fps=FPS, detail_frame=DETAIL_FRAME)
    return rounds, actions, env


def render(data, parameters, frames, review_dir):
    rounds, actions, env = frames
    side = parameters["L"]
    fc = data["fc"]
    block_fc = fc.reshape(-1, BLOCK).mean(axis=1)
    block_t = np.arange(BLOCK, len(fc) + 1, BLOCK) - (BLOCK - 1) / 2
    detail_start = int(rounds[DETAIL_FRAME])
    end = int(rounds[-1])
    raw_t = np.arange(detail_start, end + 1)

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "PingFang SC", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelcolor": SUBTLE,
        "xtick.color": SUBTLE,
        "ytick.color": SUBTLE,
        "axes.edgecolor": "#A2B2BD",
    })
    if not FFMpegWriter.isAvailable():
        from imageio_ffmpeg import get_ffmpeg_exe
        matplotlib.rcParams["animation.ffmpeg_path"] = get_ffmpeg_exe()

    figure = plt.figure(figsize=(12.8, 7.2), dpi=125, facecolor=PAPER)
    figure.text(0.064, 0.958, "生态反馈下的合作斑图", va="top",
                color=INK, fontsize=22, weight="bold")
    figure.text(0.066, 0.895,
                rf"$ {side}\times{side} $ 格点    "
                rf"$\alpha={parameters['alpha']:g}$    $\gamma={parameters['gamma']:g}$    "
                rf"$\varepsilon={parameters['epsilon']:g}$    "
                rf"$r_{{\min}}={parameters['r_min']:g}$    $r_{{\max}}={parameters['r_max']:g}$",
                va="top", color=SUBTLE, fontsize=10.5)
    time_text = figure.text(0.938, 0.957, "", va="top", ha="right",
                           color=INK, fontsize=21, weight="bold")
    metrics = figure.text(0.937, 0.895, "", va="top", ha="right",
                          color=SUBTLE, fontsize=10.5)

    y, h = 0.340, 0.474
    w = h * 7.2 / 12.8
    left, right = 0.145, 0.558
    strategy_ax = figure.add_axes([left, y, w, h])
    environment_ax = figure.add_axes([right, y, w, h])
    cmap = ListedColormap([ORANGE, BLUE])
    action_image = strategy_ax.imshow(
        actions[0].reshape(side, side), cmap=cmap, norm=BoundaryNorm([-0.5, 0.5, 1.5], cmap.N),
        origin="upper", interpolation="nearest",
    )
    environment_image = environment_ax.imshow(
        1 - env[0].reshape(side, side), cmap="YlOrRd", norm=PowerNorm(0.5, vmin=0.0, vmax=1.0),
        origin="upper", interpolation="nearest",
    )
    for ax in (strategy_ax, environment_ax):
        ax.set(xticks=[], yticks=[], aspect="equal")
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.6)
    strategy_ax.set_title("合作与背叛", color=INK, fontsize=13, weight="bold", pad=7)
    environment_ax.set_title(r"局部环境损失 $1-n_i$", color=INK, fontsize=13, weight="bold", pad=7)
    figure.legend(
        handles=[Patch(color=BLUE, label="合作"), Patch(color=ORANGE, label="背叛")],
        ncol=2, fontsize=10, frameon=False, loc="upper center",
        bbox_to_anchor=(left + w/2, y - 0.003), columnspacing=1.6, handlelength=0.9,
    )
    color_ax = figure.add_axes([right + w + 0.014, y, 0.011, h])
    key = figure.colorbar(environment_image, cax=color_ax, ticks=[0, 0.01, 0.05, 0.10, 0.25, 0.50, 1.0])
    key.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    key.ax.tick_params(length=3, labelsize=9)
    key.outline.set_linewidth(0.6)
    figure.text(right + w/2, y - 0.018, "固定平方根色标", ha="center", va="top",
                color=SUBTLE, fontsize=9.5)

    history = figure.add_axes([0.097, 0.083, 0.830, 0.184], facecolor="white")
    history.set_ylabel("合作率", fontsize=10, labelpad=8)
    history.set_xlabel("轮次（万）", fontsize=10, labelpad=3)
    history.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    history.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v/10_000:g}"))
    history.tick_params(length=3, pad=3, labelsize=9)
    history.grid(axis="y", color="#E2E9ED", lw=0.7)
    reference, = history.plot(block_t, block_fc, color="#B6C6D0", lw=0.85, zorder=2)
    raw_line, = history.plot([], [], color="#BDD0DE", lw=0.75, zorder=2)
    past, = history.plot([], [], color=BLUE, lw=1.25, zorder=3)
    cursor = history.axvline(0, color=ORANGE, lw=1.1, linestyle=":", zorder=4)
    marker, = history.plot([], [], marker="o", markersize=5.2, color=ORANGE, linestyle="none",
                           markeredgecolor="white", markeredgewidth=0.8, zorder=5, clip_on=False)
    stage = figure.text(0.097, 0.285, "全程抽样", ha="left", va="bottom",
                        fontsize=11, color=INK, weight="bold")
    caption = figure.text(0.927, 0.285, "曲线为 250 轮均值　圆点为当轮", ha="right", va="bottom",
                          color=SUBTLE, fontsize=9)

    def set_timeline(detail):
        if detail:
            history.set(xlim=(detail_start, end), ylim=(0.64, 1.025))
            history.xaxis.set_major_locator(FixedLocator(np.arange(1_487_500, end+1, 2_500)))
            history.set_yticks([0.7, 0.8, 0.9, 1.0])
            reference.set_visible(False)
            raw_line.set_data(raw_t, fc[raw_t-1])
            stage.set_text("末次回落与恢复 · 慢放")
            caption.set_text("浅线为单轮合作率　深线为 250 轮均值")
        else:
            history.set(xlim=(0, end), ylim=(0.44, 1.027))
            history.xaxis.set_major_locator(FixedLocator(np.linspace(0, end, 7)))
            history.set_yticks([0.5, 0.75, 1.0])

    set_timeline(False)
    if review_dir is not None:
        review_dir.mkdir(parents=True, exist_ok=True)
    output = HERE / "pgg_evolution_5s.mp4"
    temporary = output.with_name("pgg_evolution_5s.encoding.mp4")
    writer = FFMpegWriter(
        fps=FPS, codec="libx264",
        metadata={"title": "Spatial public goods game, 1.5 million rounds in 5 seconds"},
        extra_args=["-pix_fmt", "yuv420p", "-crf", "18", "-preset", "medium", "-movflags", "+faststart"],
    )
    frame_coop = actions.mean(axis=1)
    frame_env = env.mean(axis=1)
    trough_review = DETAIL_FRAME + np.argmin(frame_coop[DETAIL_FRAME:])
    review_frames = {0, 43, DETAIL_FRAME, int(trough_review), FRAME_COUNT - 1}
    with writer.saving(figure, str(temporary), dpi=125):
        for frame_index, step in enumerate(rounds):
            if frame_index == DETAIL_FRAME:
                set_timeline(True)
            action_image.set_data(actions[frame_index].reshape(side, side))
            environment_image.set_data(1 - env[frame_index].reshape(side, side))
            time_text.set_text(f"第 {step:,} 轮")
            metrics.set_text(f"合作率 {frame_coop[frame_index]:.2%}    平均环境 {frame_env[frame_index]:.4f}")
            stop = np.searchsorted(block_t, step, side="right")
            past.set_data(block_t[:stop], block_fc[:stop])
            cursor.set_xdata([step, step])
            marker.set_data([step], [frame_coop[frame_index]])
            writer.grab_frame(facecolor=PAPER)
            if review_dir is not None and frame_index in review_frames:
                figure.savefig(review_dir / f"frame_{frame_index:03d}.png", dpi=100, facecolor=PAPER)
    plt.close(figure)
    temporary.replace(output)
    print(f"{FRAME_COUNT} frames at {FPS} fps = {FRAME_COUNT/FPS:.2f} seconds")
    print(f"Review frames {sorted(review_frames)}")
    print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path)
    parser.add_argument("--review-dir", type=Path)
    args = parser.parse_args()
    with np.load(HERE / "trajectory.npz", allow_pickle=False) as data:
        parameters = json.loads(data["parameters"].item())
        frames = archive_frames(data, parameters, args.candidates)
        render(data, parameters, frames, args.review_dir)


if __name__ == "__main__":
    main()
