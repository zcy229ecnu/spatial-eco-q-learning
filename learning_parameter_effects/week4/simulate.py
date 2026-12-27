"""Week 4 spatial replay. Each task owns its arrays and one uninterrupted RNG stream."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from numba import njit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import scan
from scan import BLOCK, COST, DELTA, EPSILON, R_MAX, R_MIN, seed_numba

TILE = 10
ROUNDS = 900_000
SEEDS = range(5101, 5121)
SETTINGS = ((0.5, 0.996), (0.3, 0.0))
# The first 320 jobs are the planned factorial grid.
JOBS = list(product((100, 50), SEEDS, (0.6, 1.0), SETTINGS, (0, 1)))
# Supplemental matched-alpha comparison at the primary theta only.
JOBS += list(product((100, 50), SEEDS, (0.6,), ((0.5, 0.),), (0, 1)))
ROUND_FIELDS = ("cross", "low", "gap", "switch", "return_age_sum", "return_count",
                "visited0", "visited1", "visited2", "age0", "age1", "age2",
                "use0", "use1", "use2")
TILE_FIELDS = ("cooperation", "cross", "low", "gap", "switch", "return_age_sum", "return_count")


@njit(nogil=True)
def record(q, action, state, env, nb, side, alpha, gamma, rounds, theta, multi, stream, probe):
    """Observe the same synchronous decisions as advance_switches without extra draws."""
    if rounds % BLOCK or side % TILE or len(env) != side**2:
        raise ValueError("Invalid grid or block length")
    seed_numba(stream)
    size = len(env)
    bins = rounds // BLOCK
    width = side // TILE
    tile = np.array([(i // side // TILE) * width + i % side // TILE for i in range(size)])
    patches = np.zeros((bins, width**2, len(TILE_FIELDS)), np.float64)
    stats = np.zeros((rounds, len(ROUND_FIELDS)), np.float32)
    # For audit runs, retain exact pre-decision row ages and gaps at site 0.
    sample = np.empty((rounds if probe else 0, 5), np.float64)
    last = np.full((size, 3), -1, np.int32)
    seen = np.zeros(3, np.int64)
    age_sum = np.zeros(3, np.int64)
    previous = np.full(size, -1, np.int32)
    physical = state.copy()
    if not multi:
        state[:] = 2
    share = np.empty(size)
    trace = np.empty((bins, 2))
    hashes = np.empty(bins, np.uint64)
    threshold = 1.0 / (1.0 + theta)
    old_weight = 1.0 - alpha
    for b in range(bins):
        cooperation_total = 0
        environment_total = 0.0
        digest = np.uint64(1469598103934665603)
        for step in range(BLOCK):
            t = b * BLOCK + step
            # age_sum[k] = sum of t - last[i,k] over sites with prior visits.
            for k in range(3):
                stats[t, 6+k] = seen[k]
                stats[t, 9+k] = age_sum[k] / seen[k] if seen[k] else np.nan
            if probe:
                for k in range(3):
                    sample[t, k] = t - last[0, k] if last[0, k] >= 0 else -1
                sample[t, 3] = state[0]
                sample[t, 4] = q[0, state[0], 1] - q[0, state[0], 0]
            switched = 0
            returns = 0
            age_total = 0
            gap_total = 0.
            for i in range(size):
                cell = tile[i]
                s = state[i]
                gap = q[i, s, 1] - q[i, s, 0]
                gap_total += gap
                patches[b, cell, 3] += gap
                if np.random.random() < EPSILON:
                    chosen = np.random.randint(0, 2)
                else:
                    chosen = int(q[i, s, 1] > q[i, s, 0])
                action[i] = chosen
                cooperation_total += chosen
                patches[b, cell, 0] += chosen
                digest = digest ^ np.uint64(chosen + 1)
                digest = digest * np.uint64(1099511628211)
                prior = last[i, s]
                if prior < 0:
                    seen[s] += 1
                else:
                    age_sum[s] -= t - prior
                if previous[i] >= 0 and previous[i] != s:
                    switched += 1
                    patches[b, cell, 4] += 1
                    if prior >= 0:
                        returns += 1
                        age_total += t - prior
                        patches[b, cell, 5] += t - prior
                        patches[b, cell, 6] += 1
                last[i, s] = t
                previous[i] = s
                stats[t, 12+s] += 1
            for k in range(3):
                age_sum[k] += seen[k]
            low = 0
            # All five group environments must be read before any is updated.
            for i in range(size):
                if (env[i] + env[nb[i, 0]] + env[nb[i, 1]]
                        + env[nb[i, 2]] + env[nb[i, 3]]) < 1.25:
                    low += 1
                    patches[b, tile[i], 2] += 1
            for i in range(size):
                count = (action[i] + action[nb[i, 0]] + action[nb[i, 1]]
                         + action[nb[i, 2]] + action[nb[i, 3]])
                local = 0.2 * count
                share[i] = (R_MIN + (R_MAX - R_MIN) * env[i]) * COST * local
                env[i] = min(1., max(0., env[i] + DELTA * (local - threshold)))
            cross = 0
            for i in range(size):
                gross = (share[i] + share[nb[i, 0]] + share[nb[i, 1]]
                         + share[nb[i, 2]] + share[nb[i, 3]])
                reward = 0.2 * gross - COST * action[i]
                row = int(env[i] >= 1/3) + int(env[i] >= 2/3)
                if row != physical[i]:
                    cross += 1
                    patches[b, tile[i], 1] += 1
                physical[i] = row
                s = state[i]
                sn = row if multi else 2
                best = max(q[i, sn, 0], q[i, sn, 1])
                a = action[i]
                q[i, s, a] = old_weight * q[i, s, a] + alpha * (reward + gamma * best)
                state[i] = sn
                environment_total += env[i]
            stats[t, 0] = cross / size
            stats[t, 1] = low / size
            stats[t, 2] = gap_total / size
            stats[t, 3] = switched / size
            stats[t, 4] = age_total
            stats[t, 5] = returns
        trace[b, 0] = cooperation_total / (size * BLOCK)
        trace[b, 1] = environment_total / (size * BLOCK)
        hashes[b] = digest
    return trace, hashes, stats, patches, sample


def simulate(job, initial, nb, rounds, out):
    start = perf_counter()
    side, seed, theta, (alpha, gamma), multi = JOBS[job]
    stream = seed + 50_000
    trace, actions, stats, patches, sample = record(
        *initial, nb, side, alpha, gamma, rounds, theta, multi, stream, seed == min(SEEDS))
    # Preserve counts as integers represented exactly in float64; normalize only at analysis.
    tmp = out / f"{job:03}.tmp.npz"
    np.savez_compressed(tmp, job=job, seed=seed, side=side, theta=theta, alpha=alpha, gamma=gamma,
                        S=multi, stream=stream, block=BLOCK, rounds=rounds, tile=TILE,
                        trace=trace, action_digest=actions, per_round=stats, patches=patches,
                        round_fields=ROUND_FIELDS, tile_fields=TILE_FIELDS, probe=sample,
                        **dict(zip(("q", "action", "state", "env"), initial)))
    tmp.replace(out / f"{job:03}.npz")
    print(f"Completed {job:03} {JOBS[job]} in {perf_counter()-start:.2f}s", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, nargs="+", default=list(range(len(JOBS))))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    p.add_argument("--rounds", type=int, default=ROUNDS)
    a = p.parse_args()
    if (a.workers < 1 or a.rounds <= 0 or a.rounds % BLOCK or len(set(a.jobs)) != len(a.jobs)
            or min(a.jobs) < 0 or max(a.jobs) >= len(JOBS)):
        p.error("Invalid tasks, worker count or duration")
    a.output.mkdir(parents=True, exist_ok=True)
    neighbors = {s: scan.init_neighbor(s*s, s) for s in {JOBS[j][0] for j in a.jobs}}
    # initialize_branch uses NumPy's process-global seed. Initialize serially.
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        futures = []
        for j in a.jobs:
            side, seed = JOBS[j][:2]
            nb = neighbors[side]
            futures.append(pool.submit(simulate, j, scan.initial(nb, seed), nb, a.rounds, a.output))
        for f in futures:
            f.result()


if __name__ == "__main__":
    main()
