"""Record the local fields of verified oscillatory PGG trajectories."""

from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from numba import config, njit, prange, set_num_threads

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from scan import (
    BASE_ROUNDS, BLOCK, COST, DELTA, DIFFUSION, EPSILON, R_MAX, R_MIN, SEEDS,
    SIDE, THETA, advance_fixed, init_neighbor, initial, path_for, reference_advance, seed_numba,
)


ALPHAS = np.array([0.1, 0.5])
GAMMA = 0.996
BLOCK_STEPS = np.arange(1, BLOCK + 1)
EARLY_END = 225_000
LATE_LENGTH = 180_000


@njit
def record_blocks(q, action, state, env, neighbors, alpha, blocks, counts, mean_field, trace):
    population = len(action)
    for window in range(blocks):
        fc, _, _, n, selected, local_env = reference_advance(
            q, action, state, env, neighbors, GAMMA, THETA, DELTA, DIFFUSION, EPSILON,
            alpha, R_MIN, R_MAX, COST, BLOCK, BLOCK_STEPS,
        )
        c_row = counts[window]
        n_sums = np.zeros(population, dtype=np.float64)
        for t in range(BLOCK):
            for i in range(population):
                c_row[i] += selected[t, i]
                n_sums[i] += local_env[t, i]
        mean_field[window] = n_sums / BLOCK
        trace[window, 0] = fc.mean()
        trace[window, 1] = n.mean()


@njit(parallel=True)
def replay_interval(q, actions, states, env, neighbors, alphas, seeds, start, stop, first, last):
    blocks = (last - first) // BLOCK
    population = len(neighbors)
    counts = np.zeros((len(seeds), blocks, population), dtype=np.uint8)
    field = np.empty((len(seeds), blocks, population), dtype=np.float32)
    trace = np.empty((len(seeds), (stop - start) // BLOCK, 2), dtype=np.float64)
    offset = (first - start) // BLOCK
    for run in prange(len(seeds)):
        seed_numba(seeds[run] + 50_000 + start)
        a = alphas[run]
        qr, ar, sr, nr = q[run], actions[run], states[run], env[run]
        if first > start:
            trace[run, :offset] = advance_fixed(qr, ar, sr, nr, neighbors, a, GAMMA, first - start)
        record_blocks(
            qr, ar, sr, nr, neighbors, a, blocks, counts[run], field[run], trace[run, offset:offset + blocks],
        )
        if last < stop:
            trace[run, offset + blocks:] = advance_fixed(qr, ar, sr, nr, neighbors, a, GAMMA, stop - last)
    return counts, field, trace


def main():
    set_num_threads(min(len(ALPHAS) * len(SEEDS), config.NUMBA_NUM_THREADS))
    started = perf_counter()
    neighbors = init_neighbor(SIDE * SIDE, SIDE)
    alphas = np.repeat(ALPHAS, len(SEEDS))
    seeds = np.tile(SEEDS, len(ALPHAS))
    arrays = [np.stack(col) for col in zip(*(initial(neighbors, int(seed)) for seed in seeds))]
    expected = []
    for alpha in ALPHAS:
        with np.load(path_for(float(alpha), GAMMA), allow_pickle=False) as data:
            np.testing.assert_array_equal(data["seeds"], SEEDS)
            assert int(data["block"]) == BLOCK and int(data["rounds"]) == 2 * BASE_ROUNDS
            expected.append(dict(data))
    end = int(expected[0]["rounds"])
    reference = np.concatenate([data["trace"] for data in expected])

    for name, start, stop, first, last in (
        ("onset", 0, BASE_ROUNDS, 0, EARLY_END),
        ("late", BASE_ROUNDS, end, end - LATE_LENGTH, end),
    ):
        print(f"Recording {name} fields from {first + 1:,} to {last:,} on six trajectories.", flush=True)
        counts, local_env, trace = replay_interval(*arrays, neighbors, alphas, seeds, start, stop, first, last)
        np.testing.assert_allclose(
            trace, reference[:, start // BLOCK:stop // BLOCK], atol=1e-12, rtol=0,
        )
        observed = trace[:, (first - start) // BLOCK:(last - start) // BLOCK]
        np.testing.assert_allclose(counts.mean(axis=2) / BLOCK, observed[:, :, 0], atol=1e-14, rtol=0)
        np.testing.assert_allclose(local_env.mean(axis=2, dtype=np.float64), observed[:, :, 1], atol=3e-8, rtol=0)
        times = np.arange(first + BLOCK, last + 1, BLOCK)
        np.savez_compressed(
            HERE / f"{name}_fields.npz", time=times, cooperation_counts=counts, environment=local_env,
            cooperation=observed[:, :, 0], environment_mean=observed[:, :, 1],
            alpha=alphas, gamma=GAMMA, seed=seeds, side=SIDE, block=BLOCK,
        )
        print(f"Verified through round {stop:,} for all six runs.", flush=True)

    for name, array in zip(("q", "action", "state", "env"), arrays):
        np.testing.assert_array_equal(array, np.concatenate([data[name] for data in expected]))
    print(f"Replay complete in {perf_counter() - started:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
