"""Spatial eco-evolutionary Public Goods Game with independent Q-learning.

Local micro-environments co-evolve with 5-player group cooperation rates.
The main program plots the final actions and local environment.
Parallel random streams are not guaranteed to be bitwise reproducible across
runs; set USE_PARALLEL = False for strict single-seed reproducibility.
"""

import sys
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from spatial_eco_pgg import (  # noqa: E402
    advance_at_gamma as _advance_at_gamma_core,
    init_neighbor,
    initialize_state,
    seed_numba,
)

# 默认使用统一核心库中的单 Generator 确定性初始化与顺序精确推进核。
USE_PARALLEL = False


def initialize_branch(neigh, fc0, seed):
    """Deterministic single-Generator branch initializer delegated to spatial_eco_pgg."""
    return initialize_state(neigh, seed=seed, fc0=fc0, env_init="uniform", q_init="standard_normal")


def advance_at_gamma(
    Q, action, state, env, neigh,
    gamma, theta, delta, D,
    epsilon, alpha, r_min, r_max, c_cost,
    Max_t,
):
    """Fixed-gamma evolution delegated to the unified spatial_eco_pgg core kernel."""
    empty = np.empty(0, dtype=np.int64)
    fc, s0_frac, s2_frac, env_time, _, _ = _advance_at_gamma_core(
        Q, action, state, env, neigh,
        gamma, theta, delta, D,
        epsilon, alpha, r_min, r_max, c_cost,
        Max_t, empty,
    )
    return fc, s0_frac, s2_frac, env_time


def plot_spatial_pattern(action, env, L, round_number, output_stem=None):
    """画指定轮的动作与该轮更新后的环境。output_stem 为不带扩展名的保存路径。"""
    action = np.asarray(action)
    env = np.asarray(env)
    if action.ndim != 1 or env.shape != action.shape:
        raise ValueError("action 和 env 必须是长度相同的一维数组")
    if L <= 0 or action.size == 0 or action.size % L != 0:
        raise ValueError("L 必须为正数，且节点数须能被 L 整除")
    if not np.isin(action, [0, 1]).all():
        raise ValueError("动作编码应为 0（背叛）或 1（合作）")
    if not ((0.0 <= env) & (env <= 1.0)).all():
        raise ValueError("环境值应在 [0, 1] 内")

    # 与 init_neighbor 的行列坐标一致，节点 i 对应 (i // L, i % L)。
    action_grid = action.reshape(-1, L)
    env_grid = env.reshape(-1, L)
    action_cmap = ListedColormap(["#D28B43", "#17669B"])
    action_norm = BoundaryNorm([-0.5, 0.5, 1.5], action_cmap.N)

    with plt.rc_context({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.linewidth": 0.6,
        "axes.grid": False,
        "pdf.fonttype": 42,
    }):
        fig, (ax_action, ax_env) = plt.subplots(
            1, 2, figsize=(7.2, 3.8), sharex=True, sharey=True, layout="constrained"
        )
        actions = ax_action.imshow(
            action_grid, cmap=action_cmap, norm=action_norm,
            origin="upper", interpolation="nearest", aspect="equal",
        )
        environment = ax_env.imshow(
            env_grid, cmap="viridis", vmin=0, vmax=1,
            origin="upper", interpolation="nearest", aspect="equal",
        )
        ax_action.set_title("a  Strategy", loc="left", weight="bold")
        ax_env.set_title("b  Environment after update", loc="left", weight="bold")
        ax_action.set_ylabel("Row")
        for ax in (ax_action, ax_env):
            ax.set_xlabel("Column")

        strategy_key = fig.colorbar(actions, ax=ax_action, ticks=[0, 1], fraction=0.046, pad=0.035)
        strategy_key.set_ticklabels(["Defect", "Cooperate"])
        fig.colorbar(environment, ax=ax_env, ticks=[0, 0.25, 0.50, 0.75, 1], fraction=0.046, pad=0.035)
        fig.suptitle(
            f"Round {round_number:,}   |   Cooperation {action_grid.mean():.1%}"
            f"   |   Mean environment {env_grid.mean():.3f}",
            fontsize=10,
        )

        if output_stem is not None:
            output_stem = Path(output_stem)
            output_stem.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(f"{output_stem}.png", dpi=300, facecolor="white")
            fig.savefig(f"{output_stem}.pdf", dpi=300, facecolor="white")

    return fig


if __name__ == "__main__":
    start_time = time.time()
    N = 2_500
    L = 50
    Max_t = 180_000
    T_steady = 20_000
    epsilon = 0.01
    alpha = 0.1
    theta = 1.0
    delta = 0.1
    D = 0.0
    r_min = 4.0
    r_max = 8.0
    c_cost = 1.0
    seed = 2026
    gamma = 0.996

    neigh = init_neighbor(N, L)
    np.random.seed(seed)
    seed_numba(seed)
    Q, action, state, env = initialize_branch(neigh, fc0=0.5, seed=seed)
    fc, s0_frac, s2_frac, env_time = advance_at_gamma(
        Q, action, state, env, neigh,
        gamma, theta, delta, D,
        epsilon, alpha, r_min, r_max, c_cost,
        Max_t,
    )

    fc_result = np.mean(fc[-T_steady:])
    env_result = np.mean(env_time[-T_steady:])
    print(f"Mean cooperation over last {min(T_steady, Max_t):,} rounds = {fc_result:.4f}")
    print(f"Mean environment over last {min(T_steady, Max_t):,} rounds = {env_result:.4f}")

    # advance_at_gamma 原地更新数组，末轮快照直接用 action 和 env 绘制。
    output_stem = f"spatial_pattern_t{Max_t}_seed{seed}"
    plot_spatial_pattern(action, env, L, Max_t, output_stem=output_stem)
    print(f"Saved {output_stem}.png and {output_stem}.pdf")
    print(f"Elapsed time {time.time() - start_time:.2f} s")
    plt.show()
