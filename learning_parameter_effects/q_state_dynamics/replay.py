"""Record Q values and state densities while replaying two verified PGG cases."""

from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from numba import config, njit, prange, set_num_threads

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from scan import (
    BASE_ROUNDS, BLOCK, COST, DELTA, DIFFUSION, EPSILON, R_MAX, R_MIN, SEEDS,
    SIDE, THETA, init_neighbor, initial, path_for, reference_advance, seed_numba,
)


ALPHA = 0.1
GAMMAS = np.array([0.996, 0.1])
EMPTY = np.empty(0, dtype=np.int64)
SNAP_METRICS = (
    "fc", "mean_n", "p0", "p1", "p2", "qc", "qd", "dq", "greedy_c",
    "qc_s0", "qd_s0", "qc_s1", "qd_s1", "qc_s2", "qd_s2",
)
BLOCK_METRICS = ("fc_block", "mean_n_block", "p0_block", "p1_block", "p2_block")
RESULT = HERE / "q_state_trajectories.npz"


@njit
def observe(q, action, state, env, row):
    """Measure both action values at each agent's current state, after the round."""
    population = len(state)
    counts = np.zeros(3, dtype=np.int64)
    q_sums = np.zeros((3, 2), dtype=np.float64)
    cooperative_greedy = 0
    for i in range(population):
        s = state[i]
        counts[s] += 1
        q_sums[s, 0] += q[i, s, 0]
        q_sums[s, 1] += q[i, s, 1]
        cooperative_greedy += int(q[i, s, 1] > q[i, s, 0])

    row[0] = action.sum() / population
    row[1] = env.mean()
    row[2:5] = counts / population
    row[5] = q_sums[:, 1].sum() / population
    row[6] = q_sums[:, 0].sum() / population
    row[7] = row[5] - row[6]
    row[8] = cooperative_greedy / population
    for s in range(3):
        if counts[s]:
            row[9 + 2 * s] = q_sums[s, 1] / counts[s]
            row[10 + 2 * s] = q_sums[s, 0] / counts[s]
        else:
            row[9 + 2 * s:11 + 2 * s] = np.nan


@njit(parallel=True)
def replay_batch(q, actions, state, env, neighbors, gammas, seeds, start, stop):
    blocks = (stop - start) // BLOCK
    samples = np.empty((len(seeds), blocks + 1, len(SNAP_METRICS) + len(BLOCK_METRICS)))
    for run in prange(len(seeds)):
        snapshot = samples[run, 0]
        observe(q[run], actions[run], state[run], env[run], snapshot)
        snapshot[len(SNAP_METRICS):] = snapshot[:5]
        seed_numba(seeds[run] + 50_000 + start)
        for block in range(blocks):
            fc, s0, s2, n, _, _ = reference_advance(
                q[run], actions[run], state[run], env[run], neighbors,
                gammas[run], THETA, DELTA, DIFFUSION, EPSILON, ALPHA, R_MIN, R_MAX, COST, BLOCK, EMPTY,
            )
            snapshot = samples[run, block + 1]
            observe(q[run], actions[run], state[run], env[run], snapshot)
            # Preserve exact population counts in each 50-round occupancy mean.
            slots = BLOCK * len(neighbors)
            crisis = np.rint(s0.sum() * len(neighbors))
            healthy = np.rint(s2.sum() * len(neighbors))
            snapshot[len(SNAP_METRICS)] = fc.mean()
            snapshot[len(SNAP_METRICS) + 1] = n.mean()
            snapshot[len(SNAP_METRICS) + 2] = crisis / slots
            snapshot[len(SNAP_METRICS) + 3] = (slots - crisis - healthy) / slots
            snapshot[len(SNAP_METRICS) + 4] = healthy / slots
    return samples


def main():
    set_num_threads(min(len(GAMMAS) * len(SEEDS), config.NUMBA_NUM_THREADS))
    started = perf_counter()
    neighbors = init_neighbor(SIDE * SIDE, SIDE)
    gammas = np.repeat(GAMMAS, len(SEEDS))
    seeds = np.tile(SEEDS, len(GAMMAS))
    arrays = [np.stack(column) for column in zip(*(initial(neighbors, int(seed)) for seed in seeds))]
    archives = [dict(np.load(path_for(ALPHA, float(gamma)), allow_pickle=False)) for gamma in GAMMAS]
    end = int(archives[0]["rounds"])
    for archived in archives:
        np.testing.assert_array_equal(archived["seeds"], SEEDS)
        assert int(archived["rounds"]) == end == 2 * BASE_ROUNDS
        assert int(archived["block"]) == BLOCK
    reference_trace = np.concatenate([archived["trace"] for archived in archives])

    print(f"Replaying {len(seeds)} trajectories with Q and state diagnostics every {BLOCK} rounds.", flush=True)
    halves = []
    for start, stop in ((0, BASE_ROUNDS), (BASE_ROUNDS, end)):
        observed = replay_batch(*arrays, neighbors, gammas, seeds, start, stop)
        np.testing.assert_allclose(
            observed[:, 1:, len(SNAP_METRICS):len(SNAP_METRICS) + 2],
            reference_trace[:, start // BLOCK:stop // BLOCK], atol=1e-12, rtol=0,
        )
        halves.append(observed if start == 0 else observed[:, 1:])
        print(f"Verified cooperation and environment histories through round {stop:,}.", flush=True)
    for field, actual in zip(("q", "action", "state", "env"), arrays):
        np.testing.assert_array_equal(actual, np.concatenate([archived[field] for archived in archives]))

    traces = np.concatenate(halves, axis=1)
    np.testing.assert_allclose(traces[:, :, 2:5].sum(axis=2), 1, atol=1e-15, rtol=0)
    np.testing.assert_allclose(traces[:, :, -3:].sum(axis=2), 1, atol=1e-15, rtol=0)
    np.testing.assert_array_equal(traces[:, 0, 0], 0.5)
    np.savez_compressed(
        RESULT, values=traces, metrics=SNAP_METRICS + BLOCK_METRICS,
        round=np.arange(0, end + 1, BLOCK), alpha=ALPHA, gamma=gammas, seed=seeds, sample_interval=BLOCK,
    )
    print(f"Recorded {traces.shape[1]:,} time points per trajectory in {perf_counter()-started:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
