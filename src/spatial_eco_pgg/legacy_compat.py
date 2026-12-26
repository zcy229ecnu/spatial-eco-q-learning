"""Backward-compatible single-round snapshot kernels replacing legacy nbformat + exec() hacks.

Provides exact deterministic drop-in replacements for plot_spatial_snapshots.ipynb's
advance_at_gamma, including the specialized instrumentation hooks previously injected via
string replacement in coexistence_current/, delta1_current/, periodic_theta1/,
ratio_transition_current/, and snapshots_gamma09/.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from .engine import init_neighbor, initialize_legacy, seed_numba


def initialize_branch_legacy(
    neigh: np.ndarray,
    fc0: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact drop-in replacement for the legacy notebook's initialize_branch(neigh, fc0, seed)."""
    return initialize_legacy(neigh, seed=seed, fc0=fc0, env_init="uniform")


@njit
def advance_at_gamma(
    Q: np.ndarray,
    action: np.ndarray,
    state: np.ndarray,
    env: np.ndarray,
    neigh: np.ndarray,
    gamma: float,
    theta: float,
    delta: float,
    D: float,
    epsilon: float,
    alpha: float,
    r_min: float,
    r_max: float,
    c_cost: float,
    Max_t: int,
    snapshot_times: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact sequential replacement for plot_spatial_snapshots.ipynb:advance_at_gamma."""
    N = len(action)
    group_share = np.empty(N, dtype=np.float64)
    reward = np.empty(N, dtype=np.float64)
    env_new = np.empty(N, dtype=np.float64)
    state_new = np.empty(N, dtype=np.int32)
    fc = np.zeros(Max_t, dtype=np.float64)
    s0_frac = np.zeros(Max_t, dtype=np.float64)
    s2_frac = np.zeros(Max_t, dtype=np.float64)
    env_time = np.zeros(Max_t, dtype=np.float64)
    snapshot_count = len(snapshot_times)
    action_snapshots = np.empty((snapshot_count, N), dtype=np.uint8)
    env_snapshots = np.empty((snapshot_count, N), dtype=np.float64)
    snapshot_idx = 0
    threshold_fc = 1.0 / (1.0 + theta)

    for t in range(Max_t):
        for i in range(N):
            if np.random.random() < epsilon:
                a = np.random.randint(0, 2)
            elif Q[i, state[i], 0] >= Q[i, state[i], 1]:
                a = 0
            else:
                a = 1
            action[i] = a

        for i in range(N):
            nc = action[i]
            for j in range(4):
                nc += action[neigh[i, j]]
            fc_loc = nc * 0.2
            env_i = env[i]
            r_loc = r_min + (r_max - r_min) * env_i
            group_share[i] = r_loc * c_cost * fc_loc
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

        for i in range(N):
            share_sum = group_share[i]
            for j in range(4):
                share_sum += group_share[neigh[i, j]]
            reward[i] = share_sum * 0.2 - c_cost * action[i]

        total_coop = 0
        env_sum = 0.0
        s0_count = 0
        s2_count = 0

        for i in range(N):
            s = state[i]
            sn = state_new[i]
            a = action[i]
            qmax = max(Q[i, sn, 0], Q[i, sn, 1])
            Q[i, s, a] = (1.0 - alpha) * Q[i, s, a] + alpha * (reward[i] + gamma * qmax)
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

        if snapshot_idx < snapshot_count and t + 1 == snapshot_times[snapshot_idx]:
            action_snapshots[snapshot_idx, :] = action
            env_snapshots[snapshot_idx, :] = env
            snapshot_idx += 1

    return fc, s0_frac, s2_frac, env_time, action_snapshots, env_snapshots


@njit
def advance_at_gamma_with_switches(
    Q: np.ndarray,
    action: np.ndarray,
    state: np.ndarray,
    env: np.ndarray,
    neigh: np.ndarray,
    gamma: float,
    theta: float,
    delta: float,
    D: float,
    epsilon: float,
    alpha: float,
    r_min: float,
    r_max: float,
    c_cost: float,
    Max_t: int,
    snapshot_times: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """advance_at_gamma extended with exact per-round state-switch rate (for delta1_current)."""
    N = len(action)
    group_share = np.empty(N, dtype=np.float64)
    reward = np.empty(N, dtype=np.float64)
    env_new = np.empty(N, dtype=np.float64)
    state_new = np.empty(N, dtype=np.int32)
    fc = np.zeros(Max_t, dtype=np.float64)
    s0_frac = np.zeros(Max_t, dtype=np.float64)
    s2_frac = np.zeros(Max_t, dtype=np.float64)
    env_time = np.zeros(Max_t, dtype=np.float64)
    switch_time = np.empty(Max_t, dtype=np.float64)
    snapshot_count = len(snapshot_times)
    action_snapshots = np.empty((snapshot_count, N), dtype=np.uint8)
    env_snapshots = np.empty((snapshot_count, N), dtype=np.float64)
    snapshot_idx = 0
    threshold_fc = 1.0 / (1.0 + theta)

    for t in range(Max_t):
        for i in range(N):
            if np.random.random() < epsilon:
                a = np.random.randint(0, 2)
            elif Q[i, state[i], 0] >= Q[i, state[i], 1]:
                a = 0
            else:
                a = 1
            action[i] = a

        for i in range(N):
            nc = action[i]
            for j in range(4):
                nc += action[neigh[i, j]]
            fc_loc = nc * 0.2
            env_i = env[i]
            r_loc = r_min + (r_max - r_min) * env_i
            group_share[i] = r_loc * c_cost * fc_loc
            if D > 0.0:
                lap = -4.0 * env_i
                for j in range(4):
                    lap += env[neigh[i, j]]
                env_val = env_i + delta * (fc_loc - threshold_fc) + D * lap
            else:
                env_val = env_i + delta * (fc_loc - threshold_fc)
            env_val = min(1.0, max(0.0, env_val))
            env_new[i] = env_val
            state_new[i] = int(env_val >= 1.0 / 3.0) + int(env_val >= 2.0 / 3.0)

        for i in range(N):
            share_sum = group_share[i]
            for j in range(4):
                share_sum += group_share[neigh[i, j]]
            reward[i] = share_sum * 0.2 - c_cost * action[i]

        total_coop = 0
        env_sum = 0.0
        s0_count = 0
        s2_count = 0
        switch_count = 0

        for i in range(N):
            s = state[i]
            sn = state_new[i]
            a = action[i]
            qmax = max(Q[i, sn, 0], Q[i, sn, 1])
            Q[i, s, a] = (1.0 - alpha) * Q[i, s, a] + alpha * (reward[i] + gamma * qmax)
            if sn != s:
                switch_count += 1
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
        switch_time[t] = switch_count / N

        if snapshot_idx < snapshot_count and t + 1 == snapshot_times[snapshot_idx]:
            action_snapshots[snapshot_idx, :] = action
            env_snapshots[snapshot_idx, :] = env
            snapshot_idx += 1

    return fc, s0_frac, s2_frac, env_time, action_snapshots, env_snapshots, switch_time


@njit
def advance_at_gamma_with_greedy(
    Q: np.ndarray,
    action: np.ndarray,
    state: np.ndarray,
    env: np.ndarray,
    neigh: np.ndarray,
    gamma: float,
    theta: float,
    delta: float,
    D: float,
    epsilon: float,
    alpha: float,
    r_min: float,
    r_max: float,
    c_cost: float,
    Max_t: int,
    snapshot_times: np.ndarray,
    measure: int,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray,
]:
    """advance_at_gamma extended with tail greedy-preference telemetry (for coexistence_current)."""
    N = len(action)
    group_share = np.empty(N, dtype=np.float64)
    reward = np.empty(N, dtype=np.float64)
    env_new = np.empty(N, dtype=np.float64)
    state_new = np.empty(N, dtype=np.int32)
    fc = np.zeros(Max_t, dtype=np.float64)
    s0_frac = np.zeros(Max_t, dtype=np.float64)
    s2_frac = np.zeros(Max_t, dtype=np.float64)
    env_time = np.zeros(Max_t, dtype=np.float64)
    snapshot_count = len(snapshot_times)
    action_snapshots = np.empty((snapshot_count, N), dtype=np.uint8)
    env_snapshots = np.empty((snapshot_count, N), dtype=np.float64)
    greedy_snapshots = np.empty((snapshot_count, N), dtype=np.uint8)
    preferred_time = np.empty(measure, dtype=np.float64)
    times_preferring_c = np.zeros(N, dtype=np.int32)
    snapshot_idx = 0
    first_measured = Max_t - measure
    threshold_fc = 1.0 / (1.0 + theta)

    for t in range(Max_t):
        for i in range(N):
            if np.random.random() < epsilon:
                a = np.random.randint(0, 2)
            elif Q[i, state[i], 0] >= Q[i, state[i], 1]:
                a = 0
            else:
                a = 1
            action[i] = a

        for i in range(N):
            nc = action[i]
            for j in range(4):
                nc += action[neigh[i, j]]
            fc_loc = nc * 0.2
            env_i = env[i]
            r_loc = r_min + (r_max - r_min) * env_i
            group_share[i] = r_loc * c_cost * fc_loc
            if D > 0.0:
                lap = -4.0 * env_i
                for j in range(4):
                    lap += env[neigh[i, j]]
                env_val = env_i + delta * (fc_loc - threshold_fc) + D * lap
            else:
                env_val = env_i + delta * (fc_loc - threshold_fc)
            env_val = min(1.0, max(0.0, env_val))
            env_new[i] = env_val
            state_new[i] = int(env_val >= 1.0 / 3.0) + int(env_val >= 2.0 / 3.0)

        for i in range(N):
            share_sum = group_share[i]
            for j in range(4):
                share_sum += group_share[neigh[i, j]]
            reward[i] = share_sum * 0.2 - c_cost * action[i]

        total_coop = 0
        env_sum = 0.0
        s0_count = 0
        s2_count = 0
        preferred = 0
        capture = snapshot_idx < snapshot_count and t + 1 == snapshot_times[snapshot_idx]

        for i in range(N):
            s = state[i]
            sn = state_new[i]
            a = action[i]
            if measure > 0 and t >= first_measured:
                prefers_c = 1 if Q[i, s, 1] > Q[i, s, 0] else 0
                preferred += prefers_c
                times_preferring_c[i] += prefers_c
                if capture:
                    greedy_snapshots[snapshot_idx, i] = prefers_c
            qmax = max(Q[i, sn, 0], Q[i, sn, 1])
            Q[i, s, a] = (1.0 - alpha) * Q[i, s, a] + alpha * (reward[i] + gamma * qmax)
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
        if measure > 0 and t >= first_measured:
            preferred_time[t - first_measured] = preferred / N

        if capture:
            action_snapshots[snapshot_idx, :] = action
            env_snapshots[snapshot_idx, :] = env
            snapshot_idx += 1

    return (
        fc, s0_frac, s2_frac, env_time,
        action_snapshots, env_snapshots,
        preferred_time, times_preferring_c, greedy_snapshots,
    )


@njit
def advance_at_gamma_intervention(
    Q: np.ndarray,
    action: np.ndarray,
    state: np.ndarray,
    env: np.ndarray,
    neigh: np.ndarray,
    gamma: float,
    theta: float,
    delta: float,
    D: float,
    epsilon: float,
    alpha: float,
    r_min: float,
    r_max: float,
    c_cost: float,
    Max_t: int,
    snapshot_times: np.ndarray,
    cut_neighbors: bool = False,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray, np.ndarray,
]:
    """advance_at_gamma with optional fixed-neighbor-contribution intervention & Q-table snapshots."""
    N = len(action)
    group_share = np.empty(N, dtype=np.float64)
    reward = np.empty(N, dtype=np.float64)
    env_new = np.empty(N, dtype=np.float64)
    state_new = np.empty(N, dtype=np.int32)
    fc = np.zeros(Max_t, dtype=np.float64)
    s0_frac = np.zeros(Max_t, dtype=np.float64)
    s2_frac = np.zeros(Max_t, dtype=np.float64)
    env_time = np.zeros(Max_t, dtype=np.float64)
    snapshot_count = len(snapshot_times)
    action_snapshots = np.empty((snapshot_count, N), dtype=np.uint8)
    env_snapshots = np.empty((snapshot_count, N), dtype=np.float64)
    q_before = np.empty((snapshot_count, N, 2), dtype=np.float64)
    reward_at = np.empty((snapshot_count, N), dtype=np.float64)
    snapshot_idx = 0
    threshold_fc = 1.0 / (1.0 + theta)

    for t in range(Max_t):
        capture = snapshot_idx < snapshot_count and t + 1 == snapshot_times[snapshot_idx]
        if capture:
            for i in range(N):
                q_before[snapshot_idx, i, 0] = Q[i, state[i], 0]
                q_before[snapshot_idx, i, 1] = Q[i, state[i], 1]

        for i in range(N):
            if np.random.random() < epsilon:
                a = np.random.randint(0, 2)
            elif Q[i, state[i], 0] >= Q[i, state[i], 1]:
                a = 0
            else:
                a = 1
            action[i] = a

        for i in range(N):
            nc = action[i]
            for j in range(4):
                nc += action[neigh[i, j]]
            fc_loc = nc * 0.2
            env_i = env[i]
            r_loc = r_min + (r_max - r_min) * env_i
            group_share[i] = r_loc * c_cost * fc_loc
            if D > 0.0:
                lap = -4.0 * env_i
                for j in range(4):
                    lap += env[neigh[i, j]]
                env_val = env_i + delta * (fc_loc - threshold_fc) + D * lap
            else:
                env_val = env_i + delta * (fc_loc - threshold_fc)
            env_val = min(1.0, max(0.0, env_val))
            env_new[i] = env_val
            state_new[i] = int(env_val >= 1.0 / 3.0) + int(env_val >= 2.0 / 3.0)

        for i in range(N):
            if cut_neighbors:
                reward[i] = r_max * c_cost * (4.0 * (1.0 - epsilon / 2.0) + action[i]) * 0.2 - c_cost * action[i]
            else:
                share_sum = group_share[i]
                for j in range(4):
                    share_sum += group_share[neigh[i, j]]
                reward[i] = share_sum * 0.2 - c_cost * action[i]

        total_coop = 0
        env_sum = 0.0
        s0_count = 0
        s2_count = 0

        for i in range(N):
            s = state[i]
            sn = state_new[i]
            a = action[i]
            qmax = max(Q[i, sn, 0], Q[i, sn, 1])
            Q[i, s, a] = (1.0 - alpha) * Q[i, s, a] + alpha * (reward[i] + gamma * qmax)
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

        if capture:
            action_snapshots[snapshot_idx, :] = action
            reward_at[snapshot_idx, :] = reward
            env_snapshots[snapshot_idx, :] = env
            snapshot_idx += 1

    return fc, s0_frac, s2_frac, env_time, action_snapshots, env_snapshots, q_before, reward_at


__all__ = [
    "advance_at_gamma",
    "advance_at_gamma_intervention",
    "advance_at_gamma_with_greedy",
    "advance_at_gamma_with_switches",
    "init_neighbor",
    "initialize_branch_legacy",
    "seed_numba",
]
