"""Spatial eco-evolutionary Public Goods Game with independent Q-learning.

Local micro-environments co-evolve with 5-player group cooperation rates.
The main program plots the final actions and local environment.
Parallel random streams are not guaranteed to be bitwise reproducible across
runs; set USE_PARALLEL = False for strict single-seed reproducibility.
"""

import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from numba import njit, prange


# 并行随机数不保证逐次完全复现。
# 需要固定种子复现时，改为 False 后重新运行整个脚本。
USE_PARALLEL = True


@njit
def seed_numba(seed):
    np.random.seed(seed)


@njit
def init_neighbor(N, L):
    """N 为总节点数，L 为列数。"""
    if N <= 0 or L <= 0 or N % L != 0:
        raise ValueError("N 和 L 必须为正数，且 N 必须能被 L 整除")

    n_rows = N // L
    neigh = np.empty((N, 4), dtype=np.int32)

    for i in range(N):
        row = i // L
        col = i % L

        neigh[i, 0] = row * L + (col + 1) % L
        neigh[i, 1] = row * L + (col - 1) % L
        neigh[i, 2] = ((row + 1) % n_rows) * L + col
        neigh[i, 3] = ((row - 1) % n_rows) * L + col

    return neigh


def initialize_branch(neigh, fc0, seed):
    """仅在分支开始时初始化；绝热改变 gamma 时不重新初始化。"""

    N = len(neigh)
    rng = np.random.default_rng(seed)

    action = np.zeros(N, dtype=np.int32)
    n_coop = int(fc0 * N + 0.5)
    action[rng.permutation(N)[:n_coop]] = 1

    # 3 个离散环境状态: 0=危机(<1/3), 1=警戒([1/3, 2/3)), 2=健康(>=2/3)
    # Q 表按独立标准正态变量初始化。
    Q = np.random.randn(N, 3, 2)
    # Q = np.zeros((N, 3, 2), dtype=np.float64)
    # Q[:, :, 0] = q_bias * (1.0 - action[:, None])
    # Q[:, :, 1] = q_bias * action[:, None]

    rng = np.random.default_rng(seed)
    env = rng.random(N)
    if env.shape != (N,):
        raise ValueError("env0 长度必须等于 N")

    state = (
        (env >= (1.0 / 3.0)).astype(np.int32)
        + (env >= (2.0 / 3.0)).astype(np.int32)
    )

    return Q, action, state, env


@njit(parallel=USE_PARALLEL)
def advance_at_gamma(
    Q, action, state, env, neigh,
    gamma, theta, delta, D,
    epsilon, alpha, r_min, r_max, c_cost,
    Max_t
):
    """
    固定折扣因子 gamma 演化，返回时间序列。
    每位玩家同时参加以自己和4个邻居为中心的5个小组，取5个组的平均净收益。
    """
    N = len(action)
    group_share = np.empty(N, dtype=np.float64)  # 新增：存放每个中心小组的人均分红
    reward = np.empty(N, dtype=np.float64)
    env_new = np.empty(N, dtype=np.float64)
    state_new = np.empty(N, dtype=np.int32)
    fc = np.zeros(Max_t, dtype=np.float64)
    s0_frac = np.zeros(Max_t, dtype=np.float64)
    s2_frac = np.zeros(Max_t, dtype=np.float64)
    env_time = np.zeros(Max_t, dtype=np.float64)
    threshold_fc = 1.0 / (1.0 + theta)

    for t in range(Max_t):

        # 1. Stage 1: 同步使用 epsilon-贪婪规则选择动作
        for i in prange(N):
            if np.random.random() < epsilon:
                a = np.random.randint(0, 2)
            elif Q[i, state[i], 0] >= Q[i, state[i], 1]:
                a = 0
            else:
                a = 1
            action[i] = a

        # 2a. Stage 2a: 计算每个中心小组的分红、局部微环境演化及下一状态
        for i in prange(N):
            nc = action[i]
            for j in range(4):
                nc += action[neigh[i, j]]

            fc_loc = nc * 0.2
            env_i = env[i]

            # 以节点 i 为中心的小组，给每个参与者带来的毛分红
            r_loc = r_min + (r_max - r_min) * env_i
            group_share[i] = r_loc * c_cost * fc_loc

            # 局部微环境演化（支持可选空间扩散 D）
            if D > 0.0:
                lap = -4.0 * env_i
                for j in range(4):
                    lap += env[neigh[i, j]]
                env_val = env_i + delta * (fc_loc - threshold_fc) + D * lap
            else:
                env_val = env_i + delta * (fc_loc - threshold_fc)

            if env_val > 1.0:
                env_val = 1.0
            elif env_val < 0.0:
                env_val = 0.0
            env_new[i] = env_val

            if env_val < 1.0 / 3.0:
                state_new[i] = 0
            elif env_val < 2.0 / 3.0:
                state_new[i] = 1
            else:
                state_new[i] = 2

        # 2b. Stage 2b: 汇总玩家 i 参加的 5 个小组收益，计算平均净收益
        for i in prange(N):
            share_sum = group_share[i]
            for j in range(4):
                share_sum += group_share[neigh[i, j]]
            reward[i] = share_sum * 0.2 - c_cost * action[i]

        total_coop = 0
        env_sum = 0.0
        s0_count = 0
        s2_count = 0

        # 3. Stage 3: 更新 Q 表与局部环境状态，并统计指标
        for i in prange(N):
            s = state[i]
            sn = state_new[i]
            a = action[i]

            qmax = max(Q[i, sn, 0], Q[i, sn, 1])
            Q[i, s, a] = (
                (1.0 - alpha) * Q[i, s, a]
                + alpha * (reward[i] + gamma * qmax)
            )

            state[i] = sn
            env[i] = env_new[i]

            total_coop += a
            env_sum += env_new[i]
            if sn == 0:
                s0_count += 1
            elif sn == 2:
                s2_count += 1

        fc[t] = total_coop / N
        s0_frac[t] = s0_count / N
        s2_frac[t] = s2_count / N
        env_time[t] = env_sum / N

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
