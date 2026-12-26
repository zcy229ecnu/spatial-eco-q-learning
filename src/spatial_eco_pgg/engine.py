"""Unified Numba-accelerated spatial eco-evolutionary PGG Q-learning engine.

Supports:
- Bitwise-exact reproduction of the legacy notebook / learning_parameter_effects/scan.py model.
- Clean deterministic single-RNG initialization for arbitrary lattice size L and initial states.
- Fixed-environment control (delta=0, n=1), arbitrary epsilon, diffusion D >= 0,
  and causal mechanism ablations (counterfactual full-action update, Boltzmann/Softmax
  exploration, asynchronous sequential updating, Double Q-learning, well-mixed annealing,
  and random tie-breaking).
- Parallel batch evolution and block-averaged spatial field recording.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit, prange


# Default benchmark parameters matching README and reference/parameter_summary.csv
SIDE = 50
THETA = 1.0
DELTA = 0.1
DIFFUSION = 0.0
R_MIN = 4.0
R_MAX = 8.0
COST = 1.0
EPSILON = 0.01
BLOCK = 50
SEEDS = np.array([2026, 2027, 2028], dtype=np.int64)
ALPHAS = (0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0)
GAMMAS = (
    0.0, 0.1, 0.3, 0.5, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9,
    0.925, 0.95, 0.975, 0.99, 0.996, 0.999,
)

# Ablation mode integer codes for Numba dispatch
MODE_BASELINE = 0
MODE_FIXED_ENV = 1
MODE_COUNTERFACTUAL = 2
MODE_SOFTMAX = 3
MODE_ASYNC = 4
MODE_DOUBLE_Q = 5
MODE_WELL_MIXED = 6
MODE_RANDOM_TIE = 7

MODE_CODES = {
    "baseline": MODE_BASELINE,
    "fixed_env": MODE_FIXED_ENV,
    "counterfactual": MODE_COUNTERFACTUAL,
    "softmax": MODE_SOFTMAX,
    "async": MODE_ASYNC,
    "double_q": MODE_DOUBLE_Q,
    "well_mixed": MODE_WELL_MIXED,
    "random_tie": MODE_RANDOM_TIE,
}


@njit
def seed_numba(seed: int) -> None:
    """Seed Numba's thread-local Mersenne Twister RNG."""
    np.random.seed(seed)


@njit
def init_neighbor(n_agents: int, side: int) -> np.ndarray:
    """Build 4-neighbor periodic lattice adjacency array of shape (N, 4)."""
    if n_agents <= 0 or side <= 0 or n_agents % side != 0:
        raise ValueError("n_agents and side must be positive and n_agents divisible by side.")

    n_rows = n_agents // side
    neigh = np.empty((n_agents, 4), dtype=np.int32)
    for i in range(n_agents):
        row = i // side
        col = i % side
        neigh[i, 0] = row * side + (col + 1) % side
        neigh[i, 1] = row * side + (col - 1) % side
        neigh[i, 2] = ((row + 1) % n_rows) * side + col
        neigh[i, 3] = ((row - 1) % n_rows) * side + col
    return neigh


def initialize_legacy(
    neighbors: np.ndarray,
    seed: int,
    fc0: float = 0.5,
    env_init: str = "uniform",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Bitwise-compatible initializer matching plot_spatial_snapshots.ipynb & scan.py.

    When env_init == "uniform", produces exact bitwise identity with the legacy scripts.
    When env_init == "healthy", keeps identical Q and action draws while locking n = 1, state = 2.
    """
    n_agents = len(neighbors)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    action = np.zeros(n_agents, dtype=np.int32)
    n_coop = int(fc0 * n_agents + 0.5)
    action[rng.permutation(n_agents)[:n_coop]] = 1

    q = np.random.randn(n_agents, 3, 2)

    if env_init == "uniform":
        rng = np.random.default_rng(seed)
        env = rng.random(n_agents)
    elif env_init == "healthy":
        env = np.ones(n_agents, dtype=np.float64)
    else:
        raise ValueError(f"Unsupported env_init={env_init!r}; use 'uniform' or 'healthy'.")

    state = (
        (env >= (1.0 / 3.0)).astype(np.int32)
        + (env >= (2.0 / 3.0)).astype(np.int32)
    )
    return q, action, state, env


def initialize_regime_state(
    neighbors: np.ndarray,
    seed: int,
    mode: str = "random",
    r_min: float = R_MIN,
    r_max: float = R_MAX,
    gamma: float = 0.9,
    epsilon: float = EPSILON,
    cost: float = COST,
    reverse_feedback: bool = False,
    fc0: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic initializer supporting random, low, high, and half-lattice stripe regimes.

    Matches the local Bellman-consistent branch initialization of coexistence_current/ and
    ratio_transition_current/ while generalizing cleanly to arbitrary gamma, r_min, r_max,
    and Weitz reverse feedback.
    """
    q, action, state, env = initialize_state(
        neighbors, seed, fc0=fc0, env_init="uniform", q_init="standard_normal"
    )
    if mode == "random":
        return q, action, state, env

    inv_one_minus_gamma = 1.0 / max(1e-3, 1.0 - float(gamma))
    r_low_env = float(r_max if reverse_feedback else r_min)
    r_high_env = float(r_min if reverse_feedback else r_max)

    if mode == "low":
        env[:] = 0.0
        action[:] = 0
        state[:] = 0
        p_c = 0.5 * float(epsilon)
        adv_low = (0.2 * r_low_env - 1.0) * float(cost)
        expected_d = r_low_env * float(cost) * (0.8 * p_c)
        q[:, 0, 0] = expected_d * inv_one_minus_gamma
        q[:, 0, 1] = q[:, 0, 0] + min(-0.02, adv_low)
    elif mode == "high":
        env[:] = 1.0
        action[:] = 1
        state[:] = 2
        p_c = 1.0 - 0.5 * float(epsilon)
        adv_high = (0.2 * r_high_env - 1.0) * float(cost)
        expected_c = r_high_env * float(cost) * (0.2 + 0.8 * p_c) - float(cost)
        q[:, 2, 1] = expected_c * inv_one_minus_gamma
        q[:, 2, 0] = q[:, 2, 1] - max(0.02, adv_high)
    elif mode == "stripe":
        n_agents = len(neighbors)
        side = int(round(math.sqrt(n_agents)))
        if side * side != n_agents:
            raise ValueError(f"stripe initializer requires square lattice, got N={n_agents}.")
        sites = np.arange(n_agents, dtype=np.int32)
        coop_mask = (sites % side) < (side // 2)
        action[:] = coop_mask.astype(np.int32)
        env[:] = coop_mask.astype(np.float64)
        state[:] = (2 * coop_mask).astype(np.int32)
        groups = np.column_stack([sites, neighbors])
        p = 0.5 * float(epsilon) + (1.0 - float(epsilon)) * action
        r_site = r_low_env + (r_high_env - r_low_env) * env
        shares = r_site * float(cost) * p[groups].mean(axis=1)
        advantage = r_site[groups].mean(axis=1) * 0.2 * float(cost) - float(cost)
        expected = shares[groups].mean(axis=1) - float(cost) * p + (action - p) * advantage
        q[sites, state, 0] = expected * inv_one_minus_gamma - action * advantage
        q[sites, state, 1] = expected * inv_one_minus_gamma + (1 - action) * advantage
    else:
        raise ValueError(
            f"Unsupported mode={mode!r}; use 'random', 'low', 'high', or 'stripe'."
        )
    return q, action, state, env


def initialize_state(
    neighbors: np.ndarray,
    seed: int,
    fc0: float = 0.5,
    env_init: str = "uniform",
    q_init: str = "standard_normal",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Clean single-Generator deterministic initializer (no global RNG mutation)."""
    n_agents = len(neighbors)
    rng = np.random.default_rng(seed)

    action = np.zeros(n_agents, dtype=np.int32)
    n_coop = int(fc0 * n_agents + 0.5)
    action[rng.permutation(n_agents)[:n_coop]] = 1

    if q_init == "standard_normal":
        q = rng.standard_normal((n_agents, 3, 2))
    elif q_init == "zero":
        q = np.zeros((n_agents, 3, 2), dtype=np.float64)
    else:
        raise ValueError(f"Unsupported q_init={q_init!r}.")

    if env_init == "uniform":
        env = rng.random(n_agents)
    elif env_init == "healthy":
        env = np.ones(n_agents, dtype=np.float64)
    else:
        raise ValueError(f"Unsupported env_init={env_init!r}.")

    state = (
        (env >= (1.0 / 3.0)).astype(np.int32)
        + (env >= (2.0 / 3.0)).astype(np.int32)
    )
    return q, action, state, env


def initialize_regime_state(
    neighbors: np.ndarray,
    seed: int,
    mode: str = "random",
    r_min: float = R_MIN,
    r_max: float = R_MAX,
    gamma: float = 0.9,
    epsilon: float = EPSILON,
    cost: float = COST,
    reverse_feedback: bool = False,
    fc0: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic initializer supporting random, low, high, and half-lattice stripe regimes.

    Matches the local Bellman-consistent branch initialization of coexistence_current/ and
    ratio_transition_current/ while generalizing cleanly to arbitrary gamma, r_min, r_max,
    and Weitz reverse feedback.
    """
    q, action, state, env = initialize_state(
        neighbors, seed, fc0=fc0, env_init="uniform", q_init="standard_normal"
    )
    if mode == "random":
        return q, action, state, env

    inv_one_minus_gamma = 1.0 / max(1e-3, 1.0 - float(gamma))
    r_low_env = float(r_max if reverse_feedback else r_min)
    r_high_env = float(r_min if reverse_feedback else r_max)

    if mode == "low":
        env[:] = 0.0
        action[:] = 0
        state[:] = 0
        p_c = 0.5 * float(epsilon)
        adv_low = (0.2 * r_low_env - 1.0) * float(cost)
        expected_d = r_low_env * float(cost) * (0.8 * p_c)
        q[:, 0, 0] = expected_d * inv_one_minus_gamma
        q[:, 0, 1] = q[:, 0, 0] + min(-0.02, adv_low)
    elif mode == "high":
        env[:] = 1.0
        action[:] = 1
        state[:] = 2
        p_c = 1.0 - 0.5 * float(epsilon)
        adv_high = (0.2 * r_high_env - 1.0) * float(cost)
        expected_c = r_high_env * float(cost) * (0.2 + 0.8 * p_c) - float(cost)
        q[:, 2, 1] = expected_c * inv_one_minus_gamma
        q[:, 2, 0] = q[:, 2, 1] - max(0.02, adv_high)
    elif mode == "stripe":
        n_agents = len(neighbors)
        side = int(round(math.sqrt(n_agents)))
        if side * side != n_agents:
            raise ValueError(f"stripe initializer requires square lattice, got N={n_agents}.")
        sites = np.arange(n_agents, dtype=np.int32)
        coop_mask = (sites % side) < (side // 2)
        action[:] = coop_mask.astype(np.int32)
        env[:] = coop_mask.astype(np.float64)
        state[:] = (2 * coop_mask).astype(np.int32)
        groups = np.column_stack([sites, neighbors])
        p = 0.5 * float(epsilon) + (1.0 - float(epsilon)) * action
        r_site = r_low_env + (r_high_env - r_low_env) * env
        shares = r_site * float(cost) * p[groups].mean(axis=1)
        advantage = r_site[groups].mean(axis=1) * 0.2 * float(cost) - float(cost)
        expected = shares[groups].mean(axis=1) - float(cost) * p + (action - p) * advantage
        q[sites, state, 0] = expected * inv_one_minus_gamma - action * advantage
        q[sites, state, 1] = expected * inv_one_minus_gamma + (1 - action) * advantage
    else:
        raise ValueError(
            f"Unsupported mode={mode!r}; use 'random', 'low', 'high', or 'stripe'."
        )
    return q, action, state, env


@njit
def advance_blocks(
    q: np.ndarray,
    action: np.ndarray,
    state: np.ndarray,
    env: np.ndarray,
    neighbors: np.ndarray,
    alpha: float,
    gamma: float,
    epsilon: float,
    theta: float,
    delta: float,
    diffusion: float,
    r_min: float,
    r_max: float,
    cost: float,
    rounds: int,
    block: int = BLOCK,
) -> np.ndarray:
    """Advance the full spatial eco-evolutionary Q-learning model in block-averaged steps.

    Bitwise identical to learning_parameter_effects/scan.py:advance_fixed when
    diffusion == 0.0 and parameters match the benchmark defaults.
    """
    size = len(action)
    threshold = 1.0 / (1.0 + theta)
    old_weight = 1.0 - alpha
    share = np.empty(size, dtype=np.float64)
    env_new = np.empty(size, dtype=np.float64)
    n_blocks = rounds // block
    trace = np.empty((n_blocks, 2), dtype=np.float64)
    r_span = r_max - r_min

    for b in range(n_blocks):
        cooperation_total = 0
        environment_total = 0.0
        for _ in range(block):
            for i in range(size):
                if np.random.random() < epsilon:
                    chosen = np.random.randint(0, 2)
                else:
                    s = state[i]
                    chosen = int(q[i, s, 1] > q[i, s, 0])
                action[i] = chosen
                cooperation_total += chosen

            if diffusion > 0.0:
                for i in range(size):
                    count = (
                        action[i]
                        + action[neighbors[i, 0]]
                        + action[neighbors[i, 1]]
                        + action[neighbors[i, 2]]
                        + action[neighbors[i, 3]]
                    )
                    local_cooperation = 0.2 * count
                    env_i = env[i]
                    r_local = r_min + r_span * env_i
                    share[i] = r_local * cost * local_cooperation
                    lap = (
                        env[neighbors[i, 0]]
                        + env[neighbors[i, 1]]
                        + env[neighbors[i, 2]]
                        + env[neighbors[i, 3]]
                        - 4.0 * env_i
                    )
                    n_next = env_i + delta * (local_cooperation - threshold) + diffusion * lap
                    env_new[i] = min(1.0, max(0.0, n_next))
                for i in range(size):
                    env[i] = env_new[i]
            else:
                for i in range(size):
                    count = (
                        action[i]
                        + action[neighbors[i, 0]]
                        + action[neighbors[i, 1]]
                        + action[neighbors[i, 2]]
                        + action[neighbors[i, 3]]
                    )
                    local_cooperation = 0.2 * count
                    r_local = r_min + r_span * env[i]
                    share[i] = r_local * cost * local_cooperation
                    if delta != 0.0:
                        n_next = env[i] + delta * (local_cooperation - threshold)
                        env[i] = min(1.0, max(0.0, n_next))

            for i in range(size):
                gross = (
                    share[i]
                    + share[neighbors[i, 0]]
                    + share[neighbors[i, 1]]
                    + share[neighbors[i, 2]]
                    + share[neighbors[i, 3]]
                )
                s = state[i]
                chosen = action[i]
                reward = 0.2 * gross - cost * chosen
                n_next = env[i]
                sn = int(n_next >= 1.0 / 3.0) + int(n_next >= 2.0 / 3.0)
                best_next = max(q[i, sn, 0], q[i, sn, 1])
                q[i, s, chosen] = old_weight * q[i, s, chosen] + alpha * (reward + gamma * best_next)
                state[i] = sn
                environment_total += n_next

        trace[b, 0] = cooperation_total / (size * block)
        trace[b, 1] = environment_total / (size * block)
    return trace


@njit
def advance_fixed_env_blocks(
    q: np.ndarray,
    action: np.ndarray,
    state: np.ndarray,
    env: np.ndarray,
    neighbors: np.ndarray,
    alpha: float,
    gamma: float,
    epsilon: float,
    r_max: float,
    cost: float,
    rounds: int,
    block: int = BLOCK,
) -> np.ndarray:
    """Fast exact single-state kernel for fixed healthy environment (delta=0, n=1, state=2).

    Preserves exact floating-point arithmetic order of advance_blocks(..., delta=0.0, env=1.0).
    """
    size = len(action)
    old_weight = 1.0 - alpha
    share = np.empty(size, dtype=np.float64)
    n_blocks = rounds // block
    trace = np.empty((n_blocks, 2), dtype=np.float64)
    q2 = q[:, 2, :]

    for b in range(n_blocks):
        cooperation_total = 0
        for _ in range(block):
            for i in range(size):
                if np.random.random() < epsilon:
                    chosen = np.random.randint(0, 2)
                else:
                    chosen = int(q2[i, 1] > q2[i, 0])
                action[i] = chosen
                cooperation_total += chosen

            for i in range(size):
                count = (
                    action[i]
                    + action[neighbors[i, 0]]
                    + action[neighbors[i, 1]]
                    + action[neighbors[i, 2]]
                    + action[neighbors[i, 3]]
                )
                share[i] = r_max * cost * (0.2 * count)

            for i in range(size):
                gross = (
                    share[i]
                    + share[neighbors[i, 0]]
                    + share[neighbors[i, 1]]
                    + share[neighbors[i, 2]]
                    + share[neighbors[i, 3]]
                )
                chosen = action[i]
                reward = 0.2 * gross - cost * chosen
                best_next = max(q2[i, 0], q2[i, 1])
                q2[i, chosen] = old_weight * q2[i, chosen] + alpha * (reward + gamma * best_next)

        trace[b, 0] = cooperation_total / (size * block)
        trace[b, 1] = 1.0
    return trace


@njit(parallel=True)
def advance_blocks_batch(
    q: np.ndarray,
    actions: np.ndarray,
    states: np.ndarray,
    env: np.ndarray,
    neighbors: np.ndarray,
    alphas: np.ndarray,
    gammas: np.ndarray,
    epsilons: np.ndarray,
    deltas: np.ndarray,
    random_seeds: np.ndarray,
    rounds: int,
    block: int = BLOCK,
    theta: float = THETA,
    diffusion: float = DIFFUSION,
    r_min: float = R_MIN,
    r_max: float = R_MAX,
    cost: float = COST,
) -> np.ndarray:
    """Run independent trajectories in parallel across Numba threads."""
    n_runs = len(random_seeds)
    traces = np.empty((n_runs, rounds // block, 2), dtype=np.float64)
    for idx in prange(n_runs):
        seed_numba(random_seeds[idx])
        traces[idx] = advance_blocks(
            q[idx], actions[idx], states[idx], env[idx], neighbors,
            alphas[idx], gammas[idx], epsilons[idx], theta, deltas[idx],
            diffusion, r_min, r_max, cost, rounds, block,
        )
    return traces


@njit(parallel=True)
def advance_fixed_env_batch(
    q: np.ndarray,
    actions: np.ndarray,
    states: np.ndarray,
    env: np.ndarray,
    neighbors: np.ndarray,
    alphas: np.ndarray,
    gammas: np.ndarray,
    epsilons: np.ndarray,
    random_seeds: np.ndarray,
    rounds: int,
    block: int = BLOCK,
    r_max: float = R_MAX,
    cost: float = COST,
) -> np.ndarray:
    """Run fixed-healthy-environment (delta=0, n=1) trajectories in parallel."""
    n_runs = len(random_seeds)
    traces = np.empty((n_runs, rounds // block, 2), dtype=np.float64)
    for idx in prange(n_runs):
        seed_numba(random_seeds[idx])
        traces[idx] = advance_fixed_env_blocks(
            q[idx], actions[idx], states[idx], env[idx], neighbors,
            alphas[idx], gammas[idx], epsilons[idx], r_max, cost, rounds, block,
        )
    return traces


@njit
def _sigmoid(x: float) -> float:
    if x >= 0.0:
        if x > 40.0:
            return 1.0
        return 1.0 / (1.0 + math.exp(-x))
    if x < -40.0:
        return 0.0
    ex = math.exp(x)
    return ex / (1.0 + ex)


@njit
def _advance_counterfactual_fixed_env(
    q: np.ndarray,
    action: np.ndarray,
    neighbors: np.ndarray,
    alpha: float,
    gamma: float,
    epsilon: float,
    r_max: float,
    cost: float,
    rounds: int,
    block: int,
) -> np.ndarray:
    """Fixed healthy env, updating BOTH chosen and unchosen actions with exact counterfactual reward."""
    size = len(action)
    old_weight = 1.0 - alpha
    share = np.empty(size, dtype=np.float64)
    n_blocks = rounds // block
    trace = np.empty((n_blocks, 2), dtype=np.float64)
    q2 = q[:, 2, :]
    delta_pi = cost * (r_max * 0.2 - 1.0)

    for b in range(n_blocks):
        cooperation_total = 0
        for _ in range(block):
            for i in range(size):
                if np.random.random() < epsilon:
                    chosen = np.random.randint(0, 2)
                else:
                    chosen = int(q2[i, 1] > q2[i, 0])
                action[i] = chosen
                cooperation_total += chosen

            for i in range(size):
                count = (
                    action[i]
                    + action[neighbors[i, 0]]
                    + action[neighbors[i, 1]]
                    + action[neighbors[i, 2]]
                    + action[neighbors[i, 3]]
                )
                share[i] = r_max * cost * (0.2 * count)

            for i in range(size):
                gross = (
                    share[i]
                    + share[neighbors[i, 0]]
                    + share[neighbors[i, 1]]
                    + share[neighbors[i, 2]]
                    + share[neighbors[i, 3]]
                )
                chosen = action[i]
                other = 1 - chosen
                reward_chosen = 0.2 * gross - cost * chosen
                reward_other = reward_chosen + (1.0 - 2.0 * chosen) * delta_pi
                best_next = max(q2[i, 0], q2[i, 1])
                q2[i, chosen] = old_weight * q2[i, chosen] + alpha * (reward_chosen + gamma * best_next)
                q2[i, other] = old_weight * q2[i, other] + alpha * (reward_other + gamma * best_next)

        trace[b, 0] = cooperation_total / (size * block)
        trace[b, 1] = 1.0
    return trace


@njit
def _advance_softmax_fixed_env(
    q: np.ndarray,
    action: np.ndarray,
    neighbors: np.ndarray,
    alpha: float,
    gamma: float,
    beta: float,
    r_max: float,
    cost: float,
    rounds: int,
    block: int,
) -> np.ndarray:
    """Fixed healthy env with Boltzmann/Softmax exploration P(C) = sigmoid(beta * (Q_C - Q_D))."""
    size = len(action)
    old_weight = 1.0 - alpha
    share = np.empty(size, dtype=np.float64)
    n_blocks = rounds // block
    trace = np.empty((n_blocks, 2), dtype=np.float64)
    q2 = q[:, 2, :]

    for b in range(n_blocks):
        cooperation_total = 0
        for _ in range(block):
            for i in range(size):
                p_coop = _sigmoid(beta * (q2[i, 1] - q2[i, 0]))
                chosen = 1 if np.random.random() < p_coop else 0
                action[i] = chosen
                cooperation_total += chosen

            for i in range(size):
                count = (
                    action[i]
                    + action[neighbors[i, 0]]
                    + action[neighbors[i, 1]]
                    + action[neighbors[i, 2]]
                    + action[neighbors[i, 3]]
                )
                share[i] = r_max * cost * (0.2 * count)

            for i in range(size):
                gross = (
                    share[i]
                    + share[neighbors[i, 0]]
                    + share[neighbors[i, 1]]
                    + share[neighbors[i, 2]]
                    + share[neighbors[i, 3]]
                )
                chosen = action[i]
                reward = 0.2 * gross - cost * chosen
                best_next = max(q2[i, 0], q2[i, 1])
                q2[i, chosen] = old_weight * q2[i, chosen] + alpha * (reward + gamma * best_next)

        trace[b, 0] = cooperation_total / (size * block)
        trace[b, 1] = 1.0
    return trace


@njit
def _advance_async_fixed_env(
    q: np.ndarray,
    action: np.ndarray,
    neighbors: np.ndarray,
    alpha: float,
    gamma: float,
    epsilon: float,
    r_max: float,
    cost: float,
    rounds: int,
    block: int,
) -> np.ndarray:
    """Fixed healthy env with random-sequential asynchronous updates (N updates per round)."""
    size = len(action)
    old_weight = 1.0 - alpha
    n_blocks = rounds // block
    trace = np.empty((n_blocks, 2), dtype=np.float64)
    q2 = q[:, 2, :]
    # Track current cooperation count for O(1) global cooperation accounting
    coop_sum = 0
    for i in range(size):
        coop_sum += action[i]
    # Precompute group cooperation counts for O(1) reward evaluation per single-agent update
    group_counts = np.empty(size, dtype=np.int32)
    for i in range(size):
        group_counts[i] = (
            action[i]
            + action[neighbors[i, 0]]
            + action[neighbors[i, 1]]
            + action[neighbors[i, 2]]
            + action[neighbors[i, 3]]
        )
    coeff = r_max * cost * 0.04  # (1/5) * r_max * c * (1/5)

    for b in range(n_blocks):
        cooperation_total = 0.0
        for _ in range(block):
            for _step in range(size):
                i = np.random.randint(0, size)
                old_a = action[i]
                if np.random.random() < epsilon:
                    chosen = np.random.randint(0, 2)
                else:
                    chosen = int(q2[i, 1] > q2[i, 0])
                if chosen != old_a:
                    diff = chosen - old_a
                    action[i] = chosen
                    coop_sum += diff
                    group_counts[i] += diff
                    group_counts[neighbors[i, 0]] += diff
                    group_counts[neighbors[i, 1]] += diff
                    group_counts[neighbors[i, 2]] += diff
                    group_counts[neighbors[i, 3]] += diff
                total_group_coop = (
                    group_counts[i]
                    + group_counts[neighbors[i, 0]]
                    + group_counts[neighbors[i, 1]]
                    + group_counts[neighbors[i, 2]]
                    + group_counts[neighbors[i, 3]]
                )
                reward = coeff * total_group_coop - cost * chosen
                best_next = max(q2[i, 0], q2[i, 1])
                q2[i, chosen] = old_weight * q2[i, chosen] + alpha * (reward + gamma * best_next)
            cooperation_total += coop_sum / size

        trace[b, 0] = cooperation_total / block
        trace[b, 1] = 1.0
    return trace


@njit
def _advance_double_q_fixed_env(
    q: np.ndarray,
    action: np.ndarray,
    neighbors: np.ndarray,
    alpha: float,
    gamma: float,
    epsilon: float,
    r_max: float,
    cost: float,
    rounds: int,
    block: int,
) -> np.ndarray:
    """Fixed healthy env with Double Q-learning (two independent tables Q_A=q[:,1,:], Q_B=q[:,2,:])."""
    size = len(action)
    old_weight = 1.0 - alpha
    share = np.empty(size, dtype=np.float64)
    n_blocks = rounds // block
    trace = np.empty((n_blocks, 2), dtype=np.float64)
    qa = q[:, 1, :]
    qb = q[:, 2, :]

    for b in range(n_blocks):
        cooperation_total = 0
        for _ in range(block):
            for i in range(size):
                if np.random.random() < epsilon:
                    chosen = np.random.randint(0, 2)
                else:
                    chosen = int((qa[i, 1] + qb[i, 1]) > (qa[i, 0] + qb[i, 0]))
                action[i] = chosen
                cooperation_total += chosen

            for i in range(size):
                count = (
                    action[i]
                    + action[neighbors[i, 0]]
                    + action[neighbors[i, 1]]
                    + action[neighbors[i, 2]]
                    + action[neighbors[i, 3]]
                )
                share[i] = r_max * cost * (0.2 * count)

            for i in range(size):
                gross = (
                    share[i]
                    + share[neighbors[i, 0]]
                    + share[neighbors[i, 1]]
                    + share[neighbors[i, 2]]
                    + share[neighbors[i, 3]]
                )
                chosen = action[i]
                reward = 0.2 * gross - cost * chosen
                if np.random.random() < 0.5:
                    a_star = int(qa[i, 1] > qa[i, 0])
                    target = reward + gamma * qb[i, a_star]
                    qa[i, chosen] = old_weight * qa[i, chosen] + alpha * target
                else:
                    a_star = int(qb[i, 1] > qb[i, 0])
                    target = reward + gamma * qa[i, a_star]
                    qb[i, chosen] = old_weight * qb[i, chosen] + alpha * target

        trace[b, 0] = cooperation_total / (size * block)
        trace[b, 1] = 1.0
    return trace


@njit
def _advance_well_mixed_fixed_env(
    q: np.ndarray,
    action: np.ndarray,
    neighbors: np.ndarray,
    alpha: float,
    gamma: float,
    epsilon: float,
    r_max: float,
    cost: float,
    rounds: int,
    block: int,
) -> np.ndarray:
    """Annealed well-mixed control: randomly permute agent lattice positions every round.

    Preserves identical 5-group overlapping payoff mean & variance while removing spatial locality.
    """
    size = len(action)
    old_weight = 1.0 - alpha
    share = np.empty(size, dtype=np.float64)
    perm = np.arange(size, dtype=np.int32)
    site_action = np.empty(size, dtype=np.int32)
    n_blocks = rounds // block
    trace = np.empty((n_blocks, 2), dtype=np.float64)
    q2 = q[:, 2, :]

    for b in range(n_blocks):
        cooperation_total = 0
        for _ in range(block):
            # Fisher-Yates shuffle mapping lattice site s -> agent perm[s]
            for s in range(size - 1, 0, -1):
                j = np.random.randint(0, s + 1)
                tmp = perm[s]
                perm[s] = perm[j]
                perm[j] = tmp

            for s in range(size):
                agent = perm[s]
                if np.random.random() < epsilon:
                    chosen = np.random.randint(0, 2)
                else:
                    chosen = int(q2[agent, 1] > q2[agent, 0])
                action[agent] = chosen
                site_action[s] = chosen
                cooperation_total += chosen

            for s in range(size):
                count = (
                    site_action[s]
                    + site_action[neighbors[s, 0]]
                    + site_action[neighbors[s, 1]]
                    + site_action[neighbors[s, 2]]
                    + site_action[neighbors[s, 3]]
                )
                share[s] = r_max * cost * (0.2 * count)

            for s in range(size):
                agent = perm[s]
                gross = (
                    share[s]
                    + share[neighbors[s, 0]]
                    + share[neighbors[s, 1]]
                    + share[neighbors[s, 2]]
                    + share[neighbors[s, 3]]
                )
                chosen = site_action[s]
                reward = 0.2 * gross - cost * chosen
                best_next = max(q2[agent, 0], q2[agent, 1])
                q2[agent, chosen] = old_weight * q2[agent, chosen] + alpha * (reward + gamma * best_next)

        trace[b, 0] = cooperation_total / (size * block)
        trace[b, 1] = 1.0
    return trace


@njit
def _advance_random_tie_fixed_env(
    q: np.ndarray,
    action: np.ndarray,
    neighbors: np.ndarray,
    alpha: float,
    gamma: float,
    epsilon: float,
    r_max: float,
    cost: float,
    rounds: int,
    block: int,
) -> np.ndarray:
    """Fixed healthy env with symmetric random tie-breaking when Q_C == Q_D."""
    size = len(action)
    old_weight = 1.0 - alpha
    share = np.empty(size, dtype=np.float64)
    n_blocks = rounds // block
    trace = np.empty((n_blocks, 2), dtype=np.float64)
    q2 = q[:, 2, :]

    for b in range(n_blocks):
        cooperation_total = 0
        for _ in range(block):
            for i in range(size):
                if np.random.random() < epsilon:
                    chosen = np.random.randint(0, 2)
                elif q2[i, 1] > q2[i, 0]:
                    chosen = 1
                elif q2[i, 0] > q2[i, 1]:
                    chosen = 0
                else:
                    chosen = np.random.randint(0, 2)
                action[i] = chosen
                cooperation_total += chosen

            for i in range(size):
                count = (
                    action[i]
                    + action[neighbors[i, 0]]
                    + action[neighbors[i, 1]]
                    + action[neighbors[i, 2]]
                    + action[neighbors[i, 3]]
                )
                share[i] = r_max * cost * (0.2 * count)

            for i in range(size):
                gross = (
                    share[i]
                    + share[neighbors[i, 0]]
                    + share[neighbors[i, 1]]
                    + share[neighbors[i, 2]]
                    + share[neighbors[i, 3]]
                )
                chosen = action[i]
                reward = 0.2 * gross - cost * chosen
                best_next = max(q2[i, 0], q2[i, 1])
                q2[i, chosen] = old_weight * q2[i, chosen] + alpha * (reward + gamma * best_next)

        trace[b, 0] = cooperation_total / (size * block)
        trace[b, 1] = 1.0
    return trace


@njit(parallel=True)
def advance_ablation_batch(
    q: np.ndarray,
    actions: np.ndarray,
    states: np.ndarray,
    env: np.ndarray,
    neighbors: np.ndarray,
    modes: np.ndarray,
    alphas: np.ndarray,
    gammas: np.ndarray,
    epsilons: np.ndarray,
    betas: np.ndarray,
    random_seeds: np.ndarray,
    rounds: int,
    block: int = BLOCK,
    theta: float = THETA,
    delta: float = DELTA,
    diffusion: float = DIFFUSION,
    r_min: float = R_MIN,
    r_max: float = R_MAX,
    cost: float = COST,
) -> np.ndarray:
    """Run heterogeneous ablation modes in parallel across Numba threads."""
    n_runs = len(random_seeds)
    traces = np.empty((n_runs, rounds // block, 2), dtype=np.float64)
    for idx in prange(n_runs):
        seed_numba(random_seeds[idx])
        mode = modes[idx]
        a = alphas[idx]
        g = gammas[idx]
        eps = epsilons[idx]
        if mode == MODE_BASELINE:
            traces[idx] = advance_blocks(
                q[idx], actions[idx], states[idx], env[idx], neighbors,
                a, g, eps, theta, delta, diffusion, r_min, r_max, cost, rounds, block,
            )
        elif mode == MODE_FIXED_ENV:
            traces[idx] = advance_fixed_env_blocks(
                q[idx], actions[idx], states[idx], env[idx], neighbors,
                a, g, eps, r_max, cost, rounds, block,
            )
        elif mode == MODE_COUNTERFACTUAL:
            traces[idx] = _advance_counterfactual_fixed_env(
                q[idx], actions[idx], neighbors, a, g, eps, r_max, cost, rounds, block,
            )
        elif mode == MODE_SOFTMAX:
            traces[idx] = _advance_softmax_fixed_env(
                q[idx], actions[idx], neighbors, a, g, betas[idx], r_max, cost, rounds, block,
            )
        elif mode == MODE_ASYNC:
            traces[idx] = _advance_async_fixed_env(
                q[idx], actions[idx], neighbors, a, g, eps, r_max, cost, rounds, block,
            )
        elif mode == MODE_DOUBLE_Q:
            traces[idx] = _advance_double_q_fixed_env(
                q[idx], actions[idx], neighbors, a, g, eps, r_max, cost, rounds, block,
            )
        elif mode == MODE_WELL_MIXED:
            traces[idx] = _advance_well_mixed_fixed_env(
                q[idx], actions[idx], neighbors, a, g, eps, r_max, cost, rounds, block,
            )
        elif mode == MODE_RANDOM_TIE:
            traces[idx] = _advance_random_tie_fixed_env(
                q[idx], actions[idx], neighbors, a, g, eps, r_max, cost, rounds, block,
            )
    return traces


@njit
def _advance_record_fields(
    q: np.ndarray,
    action: np.ndarray,
    state: np.ndarray,
    env: np.ndarray,
    neighbors: np.ndarray,
    alpha: float,
    gamma: float,
    epsilon: float,
    theta: float,
    delta: float,
    r_min: float,
    r_max: float,
    cost: float,
    total_rounds: int,
    record_start: int,
    block: int,
    counts_out: np.ndarray,
) -> np.ndarray:
    """Evolve full model, returning block trace and recording block-summed site cooperation counts."""
    size = len(action)
    threshold = 1.0 / (1.0 + theta)
    old_weight = 1.0 - alpha
    share = np.empty(size, dtype=np.float64)
    n_blocks = total_rounds // block
    start_block = record_start // block
    trace = np.empty((n_blocks, 2), dtype=np.float64)
    r_span = r_max - r_min

    for b in range(n_blocks):
        recording = b >= start_block
        out_idx = b - start_block
        if recording:
            for i in range(size):
                counts_out[out_idx, i] = 0
        cooperation_total = 0
        environment_total = 0.0
        for _ in range(block):
            for i in range(size):
                if np.random.random() < epsilon:
                    chosen = np.random.randint(0, 2)
                else:
                    s = state[i]
                    chosen = int(q[i, s, 1] > q[i, s, 0])
                action[i] = chosen
                cooperation_total += chosen
                if recording:
                    counts_out[out_idx, i] += chosen

            for i in range(size):
                count = (
                    action[i]
                    + action[neighbors[i, 0]]
                    + action[neighbors[i, 1]]
                    + action[neighbors[i, 2]]
                    + action[neighbors[i, 3]]
                )
                local_cooperation = 0.2 * count
                r_local = r_min + r_span * env[i]
                share[i] = r_local * cost * local_cooperation
                if delta != 0.0:
                    n_next = env[i] + delta * (local_cooperation - threshold)
                    env[i] = min(1.0, max(0.0, n_next))

            for i in range(size):
                gross = (
                    share[i]
                    + share[neighbors[i, 0]]
                    + share[neighbors[i, 1]]
                    + share[neighbors[i, 2]]
                    + share[neighbors[i, 3]]
                )
                s = state[i]
                chosen = action[i]
                reward = 0.2 * gross - cost * chosen
                n_next = env[i]
                sn = int(n_next >= 1.0 / 3.0) + int(n_next >= 2.0 / 3.0)
                best_next = max(q[i, sn, 0], q[i, sn, 1])
                q[i, s, chosen] = old_weight * q[i, s, chosen] + alpha * (reward + gamma * best_next)
                state[i] = sn
                environment_total += n_next

        trace[b, 0] = cooperation_total / (size * block)
        trace[b, 1] = environment_total / (size * block)
    return trace


@njit(parallel=True)
def record_spatial_fields_batch(
    q: np.ndarray,
    actions: np.ndarray,
    states: np.ndarray,
    env: np.ndarray,
    neighbors: np.ndarray,
    alphas: np.ndarray,
    gammas: np.ndarray,
    epsilons: np.ndarray,
    deltas: np.ndarray,
    random_seeds: np.ndarray,
    total_rounds: int,
    record_start: int,
    block: int = BLOCK,
    theta: float = THETA,
    r_min: float = R_MIN,
    r_max: float = R_MAX,
    cost: float = COST,
) -> tuple[np.ndarray, np.ndarray]:
    """Run batch of trajectories and record late 50-round site cooperation counts (uint8)."""
    n_runs = len(random_seeds)
    n_agents = len(neighbors)
    rec_blocks = (total_rounds - record_start) // block
    traces = np.empty((n_runs, total_rounds // block, 2), dtype=np.float64)
    counts = np.empty((n_runs, rec_blocks, n_agents), dtype=np.uint8)
    for idx in prange(n_runs):
        seed_numba(random_seeds[idx])
        traces[idx] = _advance_record_fields(
            q[idx], actions[idx], states[idx], env[idx], neighbors,
            alphas[idx], gammas[idx], epsilons[idx], theta, deltas[idx],
            r_min, r_max, cost, total_rounds, record_start, block, counts[idx],
        )
    return traces, counts


@njit
def advance_eco_blocks(
    q: np.ndarray,
    action: np.ndarray,
    state: np.ndarray,
    env: np.ndarray,
    neighbors: np.ndarray,
    alpha: float,
    gamma: float,
    epsilon: float,
    theta: float,
    delta: float,
    diffusion: float,
    r_min: float,
    r_max: float,
    cost: float,
    rounds: int,
    block: int = BLOCK,
    reverse_feedback: bool = False,
    counterfactual: bool = False,
    tail_start: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Rich eco-evolutionary PGG kernel with diffusion, reverse (Weitz) feedback, and counterfactual mode.

    Returns:
      trace: shape (rounds // block, 7) with columns
        [0] fc, [1] env_mean, [2] p_s0, [3] p_s1, [4] p_s2, [5] state_switch_rate, [6] greedy_c
      greedy_occ: shape (N,) int32 count of rounds with t >= tail_start where Q(i, s, C) > Q(i, s, D).
    """
    size = len(action)
    threshold = 1.0 / (1.0 + theta)
    old_weight = 1.0 - alpha
    share = np.empty(size, dtype=np.float64)
    r_local = np.empty(size, dtype=np.float64)
    env_new = np.empty(size, dtype=np.float64)
    local_coop_arr = np.empty(size, dtype=np.float64)
    lap_arr = np.empty(size, dtype=np.float64)
    greedy_occ = np.zeros(size, dtype=np.int32)
    n_blocks = rounds // block
    trace = np.empty((n_blocks, 7), dtype=np.float64)
    r_span = r_max - r_min
    round_idx = 0

    for b in range(n_blocks):
        cooperation_total = 0
        environment_total = 0.0
        s0_total = 0
        s1_total = 0
        s2_total = 0
        switch_total = 0
        greedy_total = 0
        for _ in range(block):
            in_tail = round_idx >= tail_start
            for i in range(size):
                s = state[i]
                prefers_c = 1 if q[i, s, 1] > q[i, s, 0] else 0
                greedy_total += prefers_c
                if in_tail:
                    greedy_occ[i] += prefers_c
                if np.random.random() < epsilon:
                    chosen = np.random.randint(0, 2)
                else:
                    chosen = prefers_c
                action[i] = chosen
                cooperation_total += chosen

            if diffusion > 0.0:
                for i in range(size):
                    count = (
                        action[i]
                        + action[neighbors[i, 0]]
                        + action[neighbors[i, 1]]
                        + action[neighbors[i, 2]]
                        + action[neighbors[i, 3]]
                    )
                    local_cooperation = 0.2 * count
                    local_coop_arr[i] = local_cooperation
                    env_i = env[i]
                    if reverse_feedback:
                        rl = r_max - r_span * env_i
                    else:
                        rl = r_min + r_span * env_i
                    r_local[i] = rl
                    share[i] = rl * cost * local_cooperation
                    lap = (
                        env[neighbors[i, 0]]
                        + env[neighbors[i, 1]]
                        + env[neighbors[i, 2]]
                        + env[neighbors[i, 3]]
                        - 4.0 * env_i
                    )
                    lap_arr[i] = lap
                    n_next = env_i + delta * (local_cooperation - threshold) + diffusion * lap
                    env_new[i] = min(1.0, max(0.0, n_next))
            else:
                for i in range(size):
                    count = (
                        action[i]
                        + action[neighbors[i, 0]]
                        + action[neighbors[i, 1]]
                        + action[neighbors[i, 2]]
                        + action[neighbors[i, 3]]
                    )
                    local_cooperation = 0.2 * count
                    local_coop_arr[i] = local_cooperation
                    env_i = env[i]
                    if reverse_feedback:
                        rl = r_max - r_span * env_i
                    else:
                        rl = r_min + r_span * env_i
                    r_local[i] = rl
                    share[i] = rl * cost * local_cooperation
                    if delta != 0.0:
                        n_next = env_i + delta * (local_cooperation - threshold)
                        env_new[i] = min(1.0, max(0.0, n_next))
                    else:
                        env_new[i] = env_i

            for i in range(size):
                gross = (
                    share[i]
                    + share[neighbors[i, 0]]
                    + share[neighbors[i, 1]]
                    + share[neighbors[i, 2]]
                    + share[neighbors[i, 3]]
                )
                s = state[i]
                chosen = action[i]
                reward = 0.2 * gross - cost * chosen
                n_next = env_new[i]
                sn = int(n_next >= 1.0 / 3.0) + int(n_next >= 2.0 / 3.0)
                best_next = max(q[i, sn, 0], q[i, sn, 1])

                if counterfactual:
                    other = 1 - chosen
                    r_bar = 0.2 * (
                        r_local[i]
                        + r_local[neighbors[i, 0]]
                        + r_local[neighbors[i, 1]]
                        + r_local[neighbors[i, 2]]
                        + r_local[neighbors[i, 3]]
                    )
                    delta_pi = cost * (0.2 * r_bar - 1.0)
                    reward_other = reward + (1.0 - 2.0 * chosen) * delta_pi
                    if delta != 0.0 or diffusion > 0.0:
                        lc_other = local_coop_arr[i] + 0.2 * (1.0 - 2.0 * chosen)
                        lap_i = lap_arr[i] if diffusion > 0.0 else 0.0
                        n_other = env[i] + delta * (lc_other - threshold) + diffusion * lap_i
                        n_other = min(1.0, max(0.0, n_other))
                        sn_other = int(n_other >= 1.0 / 3.0) + int(n_other >= 2.0 / 3.0)
                        best_next_other = max(q[i, sn_other, 0], q[i, sn_other, 1])
                    else:
                        best_next_other = best_next
                    q[i, s, chosen] = old_weight * q[i, s, chosen] + alpha * (reward + gamma * best_next)
                    q[i, s, other] = old_weight * q[i, s, other] + alpha * (reward_other + gamma * best_next_other)
                else:
                    q[i, s, chosen] = old_weight * q[i, s, chosen] + alpha * (reward + gamma * best_next)

                if sn != s:
                    switch_total += 1
                state[i] = sn
                env[i] = n_next
                if sn == 0:
                    s0_total += 1
                elif sn == 1:
                    s1_total += 1
                else:
                    s2_total += 1
                environment_total += n_next

            round_idx += 1

        denom = float(size * block)
        trace[b, 0] = cooperation_total / denom
        trace[b, 1] = environment_total / denom
        trace[b, 2] = s0_total / denom
        trace[b, 3] = s1_total / denom
        trace[b, 4] = s2_total / denom
        trace[b, 5] = switch_total / denom
        trace[b, 6] = greedy_total / denom
    return trace, greedy_occ


@njit(parallel=True)
def advance_eco_blocks_batch(
    q: np.ndarray,
    actions: np.ndarray,
    states: np.ndarray,
    env: np.ndarray,
    neighbors: np.ndarray,
    alphas: np.ndarray,
    gammas: np.ndarray,
    epsilons: np.ndarray,
    thetas: np.ndarray,
    deltas: np.ndarray,
    diffusions: np.ndarray,
    r_mins: np.ndarray,
    r_maxs: np.ndarray,
    reverse_flags: np.ndarray,
    counterfactual_flags: np.ndarray,
    random_seeds: np.ndarray,
    rounds: int,
    block: int = BLOCK,
    cost: float = COST,
    tail_start: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Run heterogeneous eco-coupling trajectories in parallel across Numba threads."""
    n_runs = len(random_seeds)
    n_agents = len(neighbors)
    traces = np.empty((n_runs, rounds // block, 7), dtype=np.float64)
    greedy_occ = np.empty((n_runs, n_agents), dtype=np.int32)
    for idx in prange(n_runs):
        seed_numba(random_seeds[idx])
        tr, occ = advance_eco_blocks(
            q[idx], actions[idx], states[idx], env[idx], neighbors,
            alphas[idx], gammas[idx], epsilons[idx], thetas[idx], deltas[idx],
            diffusions[idx], r_mins[idx], r_maxs[idx], cost, rounds, block,
            bool(reverse_flags[idx]), bool(counterfactual_flags[idx]), tail_start,
        )
        traces[idx] = tr
        greedy_occ[idx] = occ
    return traces, greedy_occ


@njit
def _advance_record_eco_fields(
    q: np.ndarray,
    action: np.ndarray,
    state: np.ndarray,
    env: np.ndarray,
    neighbors: np.ndarray,
    alpha: float,
    gamma: float,
    epsilon: float,
    theta: float,
    delta: float,
    diffusion: float,
    r_min: float,
    r_max: float,
    cost: float,
    total_rounds: int,
    record_start: int,
    block: int,
    reverse_feedback: bool,
    counterfactual: bool,
    counts_out: np.ndarray,
    env_out: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Evolve eco-coupled model, recording block traces, 2D cooperation counts, and 2D env fields."""
    size = len(action)
    threshold = 1.0 / (1.0 + theta)
    old_weight = 1.0 - alpha
    share = np.empty(size, dtype=np.float64)
    r_local = np.empty(size, dtype=np.float64)
    env_new = np.empty(size, dtype=np.float64)
    local_coop_arr = np.empty(size, dtype=np.float64)
    lap_arr = np.empty(size, dtype=np.float64)
    env_block_sum = np.empty(size, dtype=np.float64)
    greedy_occ = np.zeros(size, dtype=np.int32)
    n_blocks = total_rounds // block
    start_block = record_start // block
    trace = np.empty((n_blocks, 7), dtype=np.float64)
    r_span = r_max - r_min
    inv_block = 1.0 / float(block)

    for b in range(n_blocks):
        recording = b >= start_block
        out_idx = b - start_block
        if recording:
            for i in range(size):
                counts_out[out_idx, i] = 0
                env_block_sum[i] = 0.0
        cooperation_total = 0
        environment_total = 0.0
        s0_total = 0
        s1_total = 0
        s2_total = 0
        switch_total = 0
        greedy_total = 0

        for _ in range(block):
            for i in range(size):
                s = state[i]
                prefers_c = 1 if q[i, s, 1] > q[i, s, 0] else 0
                greedy_total += prefers_c
                if recording:
                    greedy_occ[i] += prefers_c
                if np.random.random() < epsilon:
                    chosen = np.random.randint(0, 2)
                else:
                    chosen = prefers_c
                action[i] = chosen
                cooperation_total += chosen
                if recording:
                    counts_out[out_idx, i] += chosen

            if diffusion > 0.0:
                for i in range(size):
                    count = (
                        action[i]
                        + action[neighbors[i, 0]]
                        + action[neighbors[i, 1]]
                        + action[neighbors[i, 2]]
                        + action[neighbors[i, 3]]
                    )
                    local_cooperation = 0.2 * count
                    local_coop_arr[i] = local_cooperation
                    env_i = env[i]
                    rl = (r_max - r_span * env_i) if reverse_feedback else (r_min + r_span * env_i)
                    r_local[i] = rl
                    share[i] = rl * cost * local_cooperation
                    lap = (
                        env[neighbors[i, 0]]
                        + env[neighbors[i, 1]]
                        + env[neighbors[i, 2]]
                        + env[neighbors[i, 3]]
                        - 4.0 * env_i
                    )
                    lap_arr[i] = lap
                    n_next = env_i + delta * (local_cooperation - threshold) + diffusion * lap
                    env_new[i] = min(1.0, max(0.0, n_next))
            else:
                for i in range(size):
                    count = (
                        action[i]
                        + action[neighbors[i, 0]]
                        + action[neighbors[i, 1]]
                        + action[neighbors[i, 2]]
                        + action[neighbors[i, 3]]
                    )
                    local_cooperation = 0.2 * count
                    local_coop_arr[i] = local_cooperation
                    env_i = env[i]
                    rl = (r_max - r_span * env_i) if reverse_feedback else (r_min + r_span * env_i)
                    r_local[i] = rl
                    share[i] = rl * cost * local_cooperation
                    if delta != 0.0:
                        n_next = env_i + delta * (local_cooperation - threshold)
                        env_new[i] = min(1.0, max(0.0, n_next))
                    else:
                        env_new[i] = env_i

            for i in range(size):
                gross = (
                    share[i]
                    + share[neighbors[i, 0]]
                    + share[neighbors[i, 1]]
                    + share[neighbors[i, 2]]
                    + share[neighbors[i, 3]]
                )
                s = state[i]
                chosen = action[i]
                reward = 0.2 * gross - cost * chosen
                n_next = env_new[i]
                sn = int(n_next >= 1.0 / 3.0) + int(n_next >= 2.0 / 3.0)
                best_next = max(q[i, sn, 0], q[i, sn, 1])

                if counterfactual:
                    other = 1 - chosen
                    r_bar = 0.2 * (
                        r_local[i]
                        + r_local[neighbors[i, 0]]
                        + r_local[neighbors[i, 1]]
                        + r_local[neighbors[i, 2]]
                        + r_local[neighbors[i, 3]]
                    )
                    delta_pi = cost * (0.2 * r_bar - 1.0)
                    reward_other = reward + (1.0 - 2.0 * chosen) * delta_pi
                    if delta != 0.0 or diffusion > 0.0:
                        lc_other = local_coop_arr[i] + 0.2 * (1.0 - 2.0 * chosen)
                        lap_i = lap_arr[i] if diffusion > 0.0 else 0.0
                        n_other = env[i] + delta * (lc_other - threshold) + diffusion * lap_i
                        n_other = min(1.0, max(0.0, n_other))
                        sn_other = int(n_other >= 1.0 / 3.0) + int(n_other >= 2.0 / 3.0)
                        best_next_other = max(q[i, sn_other, 0], q[i, sn_other, 1])
                    else:
                        best_next_other = best_next
                    q[i, s, chosen] = old_weight * q[i, s, chosen] + alpha * (reward + gamma * best_next)
                    q[i, s, other] = old_weight * q[i, s, other] + alpha * (reward_other + gamma * best_next_other)
                else:
                    q[i, s, chosen] = old_weight * q[i, s, chosen] + alpha * (reward + gamma * best_next)

                if sn != s:
                    switch_total += 1
                state[i] = sn
                env[i] = n_next
                if sn == 0:
                    s0_total += 1
                elif sn == 1:
                    s1_total += 1
                else:
                    s2_total += 1
                environment_total += n_next
                if recording:
                    env_block_sum[i] += n_next

        if recording:
            for i in range(size):
                env_out[out_idx, i] = np.float32(env_block_sum[i] * inv_block)
        denom = float(size * block)
        trace[b, 0] = cooperation_total / denom
        trace[b, 1] = environment_total / denom
        trace[b, 2] = s0_total / denom
        trace[b, 3] = s1_total / denom
        trace[b, 4] = s2_total / denom
        trace[b, 5] = switch_total / denom
        trace[b, 6] = greedy_total / denom

    return trace, greedy_occ


@njit(parallel=True)
def record_eco_fields_batch(
    q: np.ndarray,
    actions: np.ndarray,
    states: np.ndarray,
    env: np.ndarray,
    neighbors: np.ndarray,
    alphas: np.ndarray,
    gammas: np.ndarray,
    epsilons: np.ndarray,
    thetas: np.ndarray,
    deltas: np.ndarray,
    diffusions: np.ndarray,
    r_mins: np.ndarray,
    r_maxs: np.ndarray,
    reverse_flags: np.ndarray,
    counterfactual_flags: np.ndarray,
    random_seeds: np.ndarray,
    total_rounds: int,
    record_start: int,
    block: int = BLOCK,
    cost: float = COST,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run batch of eco-coupled trajectories and record 2D cooperation counts & env fields."""
    n_runs = len(random_seeds)
    n_agents = len(neighbors)
    rec_blocks = (total_rounds - record_start) // block
    traces = np.empty((n_runs, total_rounds // block, 7), dtype=np.float64)
    counts = np.empty((n_runs, rec_blocks, n_agents), dtype=np.uint8)
    env_fields = np.empty((n_runs, rec_blocks, n_agents), dtype=np.float32)
    greedy_occ = np.empty((n_runs, n_agents), dtype=np.int32)
    for idx in prange(n_runs):
        seed_numba(random_seeds[idx])
        tr, occ = _advance_record_eco_fields(
            q[idx], actions[idx], states[idx], env[idx], neighbors,
            alphas[idx], gammas[idx], epsilons[idx], thetas[idx], deltas[idx],
            diffusions[idx], r_mins[idx], r_maxs[idx], cost,
            total_rounds, record_start, block,
            bool(reverse_flags[idx]), bool(counterfactual_flags[idx]),
            counts[idx], env_fields[idx],
        )
        traces[idx] = tr
        greedy_occ[idx] = occ
    return traces, counts, env_fields, greedy_occ


@njit
def advance_global_pool_eco(
    q: np.ndarray,
    action: np.ndarray,
    neighbors: np.ndarray,
    alpha: float,
    gamma: float,
    epsilon: float,
    theta: float,
    delta: float,
    r_min: float,
    r_max: float,
    cost: float,
    rounds: int,
    reverse_feedback: bool = True,
    counterfactual: bool = False,
    n_init: float = 0.5,
) -> np.ndarray:
    """Global-pool (D -> infinity, Weitz et al. 2016) shared-resource kernel returning round-by-round trace.

    Returns array of shape (rounds, 7): [fc, n_global, is_s0, is_s1, is_s2, state_switch, greedy_c].
    """
    size = len(action)
    threshold = 1.0 / (1.0 + theta)
    old_weight = 1.0 - alpha
    share = np.empty(size, dtype=np.float64)
    trace = np.empty((rounds, 7), dtype=np.float64)
    r_span = r_max - r_min
    n_global = n_init
    s_global = int(n_global >= 1.0 / 3.0) + int(n_global >= 2.0 / 3.0)
    inv_size = 1.0 / float(size)

    for t in range(rounds):
        coop_sum = 0
        greedy_sum = 0
        for i in range(size):
            prefers_c = 1 if q[i, s_global, 1] > q[i, s_global, 0] else 0
            greedy_sum += prefers_c
            if np.random.random() < epsilon:
                chosen = np.random.randint(0, 2)
            else:
                chosen = prefers_c
            action[i] = chosen
            coop_sum += chosen

        fc_step = coop_sum * inv_size
        r_loc = (r_max - r_span * n_global) if reverse_feedback else (r_min + r_span * n_global)
        for i in range(size):
            cnt = (
                action[i]
                + action[neighbors[i, 0]]
                + action[neighbors[i, 1]]
                + action[neighbors[i, 2]]
                + action[neighbors[i, 3]]
            )
            share[i] = r_loc * cost * (0.2 * cnt)

        n_next = min(1.0, max(0.0, n_global + delta * (fc_step - threshold)))
        sn = int(n_next >= 1.0 / 3.0) + int(n_next >= 2.0 / 3.0)
        sw = 1.0 if sn != s_global else 0.0
        delta_pi = cost * (0.2 * r_loc - 1.0)

        for i in range(size):
            gross = (
                share[i]
                + share[neighbors[i, 0]]
                + share[neighbors[i, 1]]
                + share[neighbors[i, 2]]
                + share[neighbors[i, 3]]
            )
            chosen = action[i]
            reward = 0.2 * gross - cost * chosen
            best_next = max(q[i, sn, 0], q[i, sn, 1])
            q[i, s_global, chosen] = old_weight * q[i, s_global, chosen] + alpha * (reward + gamma * best_next)
            if counterfactual:
                other = 1 - chosen
                reward_other = reward + (1.0 - 2.0 * chosen) * delta_pi
                q[i, s_global, other] = old_weight * q[i, s_global, other] + alpha * (reward_other + gamma * best_next)

        n_global = n_next
        s_global = sn
        trace[t, 0] = fc_step
        trace[t, 1] = n_global
        trace[t, 2] = 1.0 if sn == 0 else 0.0
        trace[t, 3] = 1.0 if sn == 1 else 0.0
        trace[t, 4] = 1.0 if sn == 2 else 0.0
        trace[t, 5] = sw
        trace[t, 6] = greedy_sum * inv_size
    return trace


@njit(parallel=True)
def advance_global_pool_eco_batch(
    q: np.ndarray,
    actions: np.ndarray,
    neighbors: np.ndarray,
    alphas: np.ndarray,
    gammas: np.ndarray,
    epsilons: np.ndarray,
    thetas: np.ndarray,
    deltas: np.ndarray,
    r_mins: np.ndarray,
    r_maxs: np.ndarray,
    reverse_flags: np.ndarray,
    counterfactual_flags: np.ndarray,
    random_seeds: np.ndarray,
    rounds: int,
    cost: float = COST,
    n_init: float = 0.5,
) -> np.ndarray:
    """Run global-pool (D -> infinity) eco-coupled trajectories in parallel."""
    n_runs = len(random_seeds)
    traces = np.empty((n_runs, rounds, 7), dtype=np.float64)
    for idx in prange(n_runs):
        seed_numba(random_seeds[idx])
        traces[idx] = advance_global_pool_eco(
            q[idx], actions[idx], neighbors,
            alphas[idx], gammas[idx], epsilons[idx], thetas[idx], deltas[idx],
            r_mins[idx], r_maxs[idx], cost, rounds,
            bool(reverse_flags[idx]), bool(counterfactual_flags[idx]), n_init,
        )
    return traces
