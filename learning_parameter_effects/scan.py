"""Scan learning parameters from independent random starts in the spatial PGG."""

import argparse
import csv
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from numba import config, njit, prange, set_num_threads


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "periodic_theta1"))
from periodic_search import advance as reference_advance, init_neighbor, initial, seed_numba

SIDE = 50
THETA, DELTA, DIFFUSION = 1.0, 0.1, 0.0
R_MIN, R_MAX, COST, EPSILON = 4.0, 8.0, 1.0, 0.01
SEEDS = np.array([2026, 2027, 2028], dtype=np.int64)
BLOCK = 50
BASE_ROUNDS = 900_000
ALPHAS = (0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0)
GAMMAS = (0.0, 0.1, 0.3, 0.5, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9,
          0.925, 0.95, 0.975, 0.99, 0.996, 0.999)
CACHE = HERE / "checkpoints"
REFERENCE = HERE.parent / "reference" / "parameter_summary.csv"


@njit
def advance_fixed(q, action, state, env, neighbors, alpha, gamma, rounds):
    """The notebook update at the fixed ecological settings, sampled in blocks."""
    size = len(action)
    threshold = 1.0 / (1.0 + THETA)
    old_weight = 1.0 - alpha
    share = np.empty(size, dtype=np.float64)
    trace = np.empty((rounds // BLOCK, 2), dtype=np.float64)

    for block in range(len(trace)):
        cooperation_total = 0
        environment_total = 0.0
        for _ in range(BLOCK):
            for i in range(size):
                if np.random.random() < EPSILON:
                    chosen = np.random.randint(0, 2)
                else:
                    s = state[i]
                    chosen = int(q[i, s, 1] > q[i, s, 0])
                action[i] = chosen
                cooperation_total += chosen

            for i in range(size):
                count = (action[i] + action[neighbors[i, 0]] + action[neighbors[i, 1]]
                         + action[neighbors[i, 2]] + action[neighbors[i, 3]])
                local_cooperation = 0.2 * count
                r_local = R_MIN + (R_MAX - R_MIN) * env[i]
                share[i] = r_local * COST * local_cooperation
                n_next = env[i] + DELTA * (local_cooperation - threshold)
                env[i] = min(1.0, max(0.0, n_next))

            for i in range(size):
                gross = (share[i] + share[neighbors[i, 0]] + share[neighbors[i, 1]]
                         + share[neighbors[i, 2]] + share[neighbors[i, 3]])
                s = state[i]
                chosen = action[i]
                reward = 0.2 * gross - COST * chosen
                n_next = env[i]
                sn = int(n_next >= 1.0 / 3.0) + int(n_next >= 2.0 / 3.0)
                best_next = max(q[i, sn, 0], q[i, sn, 1])
                q[i, s, chosen] = old_weight * q[i, s, chosen] + alpha * (reward + gamma * best_next)
                state[i] = sn
                environment_total += n_next

        trace[block, 0] = cooperation_total / (size * BLOCK)
        trace[block, 1] = environment_total / (size * BLOCK)
    return trace


@njit(nogil=True)
def advance_switches(q, action, state, env, neighbors, alpha, gamma, rounds,
                     theta, R, S, rng):
    """Advance one trajectory with explicit reward and state switches.

    ``R`` selects the ecological multiplier.  When it is false every group
    uses ``R_MAX``.  ``S`` selects the environment-indexed Q rows.  When it is
    false the trajectory is kept on row 2 for action selection, bootstrap,
    and the state carried to the next round.  Seeding happens inside the
    kernel so the random stream is part of the trajectory definition.

    The update order intentionally matches :func:`advance_fixed`, including
    its in-place environment update.  With ``R=S=1`` and the same ``rng`` the
    two kernels therefore have identical traces and final arrays.
    """
    seed_numba(rng)
    size = len(action)
    threshold = 1.0 / (1.0 + theta)
    old_weight = 1.0 - alpha
    share = np.empty(size, dtype=np.float64)
    trace = np.empty((rounds // BLOCK, 2), dtype=np.float64)
    action_digest = np.empty(rounds // BLOCK, dtype=np.uint64)

    for block in range(len(trace)):
        cooperation_total = 0
        environment_total = 0.0
        digest = np.uint64(1469598103934665603)
        for _ in range(BLOCK):
            for i in range(size):
                if np.random.random() < EPSILON:
                    chosen = np.random.randint(0, 2)
                else:
                    s = 2 if not S else state[i]
                    chosen = int(q[i, s, 1] > q[i, s, 0])
                action[i] = chosen
                cooperation_total += chosen
                digest = digest ^ np.uint64(chosen + 1)
                digest = digest * np.uint64(1099511628211)

            for i in range(size):
                count = (action[i] + action[neighbors[i, 0]] + action[neighbors[i, 1]]
                         + action[neighbors[i, 2]] + action[neighbors[i, 3]])
                local_cooperation = 0.2 * count
                r_local = R_MIN + (R_MAX - R_MIN) * env[i] if R else R_MAX
                share[i] = r_local * COST * local_cooperation
                n_next = env[i] + DELTA * (local_cooperation - threshold)
                env[i] = min(1.0, max(0.0, n_next))

            for i in range(size):
                gross = (share[i] + share[neighbors[i, 0]] + share[neighbors[i, 1]]
                         + share[neighbors[i, 2]] + share[neighbors[i, 3]])
                reward = 0.2 * gross - COST * action[i]
                s = 2 if not S else state[i]
                chosen = action[i]
                sn = 2 if not S else (int(env[i] >= 1.0 / 3.0)
                                     + int(env[i] >= 2.0 / 3.0))
                best_next = max(q[i, sn, 0], q[i, sn, 1])
                q[i, s, chosen] = old_weight * q[i, s, chosen] + alpha * (reward + gamma * best_next)
                state[i] = sn
                environment_total += env[i]

        trace[block, 0] = cooperation_total / (size * BLOCK)
        trace[block, 1] = environment_total / (size * BLOCK)
        action_digest[block] = digest
    return trace, action_digest


@njit(nogil=True)
def advance_week3(q, action, state, env, neighbors, alpha, gamma, rounds,
                  theta, payoff_mode, state_mode, upper_boundary, fixed_r,
                  transition_cdf, rng, external_rng, burn_in):
    """Week 3 kernel with explicit payoff, state, and boundary alternatives.

    ``payoff_mode=0`` uses the ecological multiplier and ``1`` uses the
    supplied fixed mean multiplier. ``state_mode=0`` reads the local
    environment with the supplied boundaries. ``state_mode=1`` samples the
    next Q row from the supplied exogenous Markov transition CDF. The state
    occupancy and transition counts refer to decisions after burn_in.
    Mode 2 stays on row 2. Only exploration consumes the seeded Numba RNG.
    """
    if rounds % BLOCK or burn_in % BLOCK or not 0 <= burn_in < rounds:
        raise ValueError("Invalid block or burn-in length")
    seed_numba(rng)
    size = len(action)
    threshold = 1.0 / (1.0 + theta)
    old_weight = 1.0 - alpha
    share = np.empty(size, dtype=np.float64)
    trace = np.empty((rounds // BLOCK, 2), dtype=np.float64)
    action_digest = np.empty(rounds // BLOCK, dtype=np.uint64)
    pre_env = 0.0
    for i in range(size):
        if state_mode == 0:
            state[i] = int(env[i] >= 1.0 / 3.0) + int(env[i] >= upper_boundary)
        elif state_mode == 2:
            state[i] = 2
    transition_counts = np.zeros((3, 3), dtype=np.int64)

    for block in range(len(trace)):
        cooperation_total = 0
        environment_total = 0.0
        digest = np.uint64(1469598103934665603)
        for _ in range(BLOCK):
            for i in range(size):
                if np.random.random() < EPSILON:
                    chosen = np.random.randint(0, 2)
                else:
                    chosen = int(q[i, state[i], 1] > q[i, state[i], 0])
                action[i] = chosen
                cooperation_total += chosen
                digest = digest ^ np.uint64(chosen + 1)
                digest = digest * np.uint64(1099511628211)

            for i in range(size):
                count = (action[i] + action[neighbors[i, 0]] + action[neighbors[i, 1]]
                         + action[neighbors[i, 2]] + action[neighbors[i, 3]])
                local_cooperation = 0.2 * count
                if block >= burn_in // BLOCK:
                    pre_env += env[i]
                if payoff_mode == 1:
                    r_local = fixed_r
                else:
                    r_local = R_MIN + (R_MAX - R_MIN) * env[i]
                share[i] = r_local * COST * local_cooperation
                n_next = env[i] + DELTA * (local_cooperation - threshold)
                env[i] = min(1.0, max(0.0, n_next))

            for i in range(size):
                gross = (share[i] + share[neighbors[i, 0]] + share[neighbors[i, 1]]
                         + share[neighbors[i, 2]] + share[neighbors[i, 3]])
                reward = 0.2 * gross - COST * action[i]
                old_state = state[i]
                if state_mode == 1:
                    u = external_rng.random()
                    if u < transition_cdf[old_state, 0]:
                        sn = 0
                    elif u < transition_cdf[old_state, 1]:
                        sn = 1
                    else:
                        sn = 2
                elif state_mode == 2:
                    sn = 2
                else:
                    sn = int(env[i] >= 1.0 / 3.0) + int(env[i] >= upper_boundary)
                best_next = max(q[i, sn, 0], q[i, sn, 1])
                chosen = action[i]
                q[i, old_state, chosen] = old_weight * q[i, old_state, chosen] + alpha * (reward + gamma * best_next)
                state[i] = sn
                if block >= burn_in // BLOCK:
                    transition_counts[old_state, sn] += 1
                environment_total += env[i]

        trace[block, 0] = cooperation_total / (size * BLOCK)
        trace[block, 1] = environment_total / (size * BLOCK)
        action_digest[block] = digest
    return trace, action_digest, pre_env / (size * (rounds - burn_in)), transition_counts


@njit(parallel=True)
def advance_batch(q, actions, states, env, neighbors, settings, random_seeds, rounds):
    traces = np.empty((len(settings), rounds // BLOCK, 2), dtype=np.float64)
    for index in prange(len(settings)):
        seed_numba(random_seeds[index])
        alpha, gamma = settings[index]
        traces[index] = advance_fixed(
            q[index], actions[index], states[index], env[index], neighbors, alpha, gamma, rounds
        )
    return traces


def check_model(neighbors):
    """Use the same random draws and compare every final array to the notebook."""
    rounds = 2_000
    for alpha, gamma, seed in ((0.1, 0.996, 2026), (0.025, 0.999, 2027), (0.7, 0.1, 2028)):
        baseline = initial(neighbors, seed)
        other = tuple(value.copy() for value in baseline)
        assert baseline[1].mean() == 0.5
        seed_numba(seed + 50_000)
        f_c, _, _, env, _, _ = reference_advance(
            *baseline, neighbors, gamma, THETA, DELTA, DIFFUSION,
            EPSILON, alpha, R_MIN, R_MAX, COST, rounds, np.empty(0, dtype=np.int64),
        )
        seed_numba(seed + 50_000)
        trace = advance_fixed(*other, neighbors, alpha, gamma, rounds)
        for expected, actual in zip(baseline, other):
            np.testing.assert_array_equal(actual, expected)
        np.testing.assert_allclose(trace[:, 0], f_c.reshape(-1, BLOCK).mean(axis=1), rtol=0, atol=1e-15)
        np.testing.assert_allclose(trace[:, 1], env.reshape(-1, BLOCK).mean(axis=1), rtol=0, atol=1e-13)
    print("Verified trajectory and final arrays against the notebook update.", flush=True)


def path_for(alpha, gamma):
    return CACHE / f"a{alpha:g}_g{gamma:g}.npz"


def evolve(neighbors, points, target_rounds):
    """Start each parameter and seed afresh, or extend its own trajectory."""
    fields, histories = [], []
    for alpha, gamma in points:
        path = path_for(alpha, gamma)
        if path.exists():
            with np.load(path, allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved["seeds"], SEEDS)
                fields.append(tuple(saved[name] for name in ("q", "action", "state", "env")))
                histories.append(saved["trace"])
        else:
            fields.append(tuple(np.stack(column) for column in zip(
                *(initial(neighbors, int(seed)) for seed in SEEDS)
            )))
            histories.append(np.empty((len(SEEDS), 0, 2), dtype=np.float64))

    previous = histories[0].shape[1] * BLOCK
    assert all(series.shape[1] * BLOCK == previous for series in histories)
    rounds = target_rounds - previous
    if rounds <= 0 or rounds % BLOCK:
        raise ValueError("Target must add a positive multiple of the sampling block.")
    arrays = [np.concatenate(column) for column in zip(*fields)]
    settings = np.repeat(np.asarray(points), len(SEEDS), axis=0)
    # A reproducible, disjoint random stream for each seed and continuation interval.
    rng_seeds = np.tile(SEEDS + 50_000 + previous, len(points))
    started = perf_counter()
    traces = advance_batch(*arrays, neighbors, settings, rng_seeds, rounds)

    for index, (alpha, gamma) in enumerate(points):
        runs = slice(index * len(SEEDS), (index + 1) * len(SEEDS))
        path = path_for(alpha, gamma)
        temporary = path.with_suffix(".tmp.npz")
        np.savez_compressed(
            temporary, trace=np.concatenate([histories[index], traces[runs]], axis=1),
            seeds=SEEDS, alpha=alpha, gamma=gamma, block=BLOCK, rounds=target_rounds,
            q=arrays[0][runs], action=arrays[1][runs], state=arrays[2][runs], env=arrays[3][runs],
        )
        temporary.replace(path)
    minutes = (perf_counter() - started) / 60
    described = " ".join(f"({alpha:g},{gamma:g})" for alpha, gamma in points)
    print(f"{target_rounds:>9,} rounds | {minutes:.2f} min | {described}", flush=True)


def run_points(neighbors, points, target_rounds, threads):
    """Resume only the selected trajectories, keeping the random stream for each interval."""
    by_length = {}
    for point in points:
        path = path_for(*point)
        previous = 0
        if path.exists():
            with np.load(path, allow_pickle=False) as saved:
                previous = int(saved["rounds"])
        if previous < target_rounds:
            by_length.setdefault(previous, []).append(point)

    # Keep enough independent runs to occupy the worker threads.
    chunk = max(1, threads // len(SEEDS))
    for group in by_length.values():
        for offset in range(0, len(group), chunk):
            evolve(neighbors, group[offset:offset + chunk], target_rounds)


def reproduce(neighbors, points, threads):
    """Recreate the original continuation schedule, including the seed changes at each stage."""
    with REFERENCE.open(encoding="utf-8-sig", newline="") as handle:
        targets = {
            (float(row["alpha"]), float(row["gamma"])): int(row["rounds"])
            for row in csv.DictReader(handle)
        }
    stages = sorted(set(targets.values()))
    for point in points:
        if point not in targets:
            raise ValueError(f"Point {point} is outside the reference grid.")
        path = path_for(*point)
        if path.exists():
            with np.load(path, allow_pickle=False) as saved:
                previous = int(saved["rounds"])
            if previous not in stages or previous > targets[point]:
                raise ValueError(f"Checkpoint {path.name} is outside the reference schedule. Use a clean checkout.")
    for target in stages:
        subset = [point for point in points if targets[point] >= target]
        if subset:
            run_points(neighbors, subset, target, threads)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--rounds", type=int, default=BASE_ROUNDS, help="Total rounds per trajectory.")
    mode.add_argument("--reproduce", action="store_true", help="Use the reference continuation schedule.")
    mode.add_argument("--verify-only", action="store_true", help="Check the simulation against the notebook and exit.")
    parser.add_argument("--point", type=float, nargs=2, action="append", metavar=("ALPHA", "GAMMA"))
    parser.add_argument("--threads", type=int, default=min(20, config.NUMBA_NUM_THREADS))
    parser.add_argument("--verify", action="store_true", help="Check the model before running a scan.")
    args = parser.parse_args()
    if args.rounds < BLOCK or args.rounds % BLOCK:
        parser.error(f"--rounds must be a positive multiple of {BLOCK}.")
    if not 1 <= args.threads <= config.NUMBA_NUM_THREADS:
        parser.error(f"--threads must be between 1 and {config.NUMBA_NUM_THREADS}.")
    set_num_threads(args.threads)
    neighbors = init_neighbor(SIDE * SIDE, SIDE)
    if args.verify or args.verify_only:
        check_model(neighbors)
    if args.verify_only:
        return

    # Visit the reference row and the high-discount region early.
    alpha_order = sorted(ALPHAS, key=lambda alpha: alpha != 0.1)
    priority = (0.1, 0.7, 0.9, 0.99, 0.996, 0.999)
    gamma_order = [gamma for gamma in priority if gamma in GAMMAS]
    gamma_order.extend(gamma for gamma in GAMMAS if gamma not in priority)
    selected = list(dict.fromkeys(tuple(point) for point in args.point)) if args.point else [
        (alpha, gamma) for alpha in alpha_order for gamma in gamma_order
    ]
    if any(not (0 < alpha <= 1 and 0 <= gamma < 1) for alpha, gamma in selected):
        parser.error("Use 0 < alpha <= 1 and 0 <= gamma < 1.")

    CACHE.mkdir(exist_ok=True)
    if args.reproduce:
        reproduce(neighbors, selected, args.threads)
    else:
        run_points(neighbors, selected, args.rounds, args.threads)
    print("Scan complete.", flush=True)


if __name__ == "__main__":
    main()
