"""Probe cooperation and oscillation under rmax = rho*rmin in the current model."""

import csv
from pathlib import Path
import time

import nbformat
import numpy as np
from numba import njit, prange, set_num_threads, config


HERE = Path(__file__).resolve().parent
NOTEBOOK = HERE.parent / "plot_spatial_snapshots.ipynb"
MODEL = {}
source = next(cell.source for cell in nbformat.read(NOTEBOOK, as_version=4).cells
              if cell.cell_type == "code")
assert source.count("USE_PARALLEL = True") == 1
exec(compile(source.replace("USE_PARALLEL = True", "USE_PARALLEL = False", 1),
             str(NOTEBOOK), "exec"), MODEL)
advance = MODEL["advance_at_gamma"]
seed_numba = MODEL["seed_numba"]
init_neighbor = MODEL["init_neighbor"]
initialize = MODEL["initialize_branch"]

RMIN = 4.0
ALPHA = 0.1
GAMMA = 0.9
EPS = 0.01
THETA = 1.0
DELTA = 0.1
BLOCK = 250
RUN = 180_000
WINDOW = 30_000
SEEDS = [2026, 2027, 2028]
MODES = ["low", "random", "high"]
RATIO = [1.10, 1.20, 1.225, 1.25, 1.275, 1.30, 1.325, 1.35, 1.40,
         1.45, 1.50, 1.55, 1.60, 1.70, 1.80, 1.90, 2.00]
EMPTY = np.empty(0, dtype=np.int64)


@njit(parallel=True)
def block_run(q, action, state, env, neigh, upper, seeds, rounds):
    result = np.empty((len(seeds), rounds // BLOCK, 2))
    for j in prange(len(seeds)):
        seed_numba(seeds[j])
        fc, _, _, n, _, _ = advance(
            q[j], action[j], state[j], env[j], neigh,
            GAMMA, THETA, DELTA, 0.0, EPS, ALPHA, RMIN, upper[j], 1.0, rounds, EMPTY,
        )
        for i in range(rounds // BLOCK):
            result[j, i, 0] = np.mean(fc[i*BLOCK:(i+1)*BLOCK])
            result[j, i, 1] = np.mean(n[i*BLOCK:(i+1)*BLOCK])
    return result


def start(neigh, rho, mode, seed):
    np.random.seed(seed)
    q, actions, state, env = initialize(neigh, 0.5, seed)
    low_p = EPS / 2
    if mode == "low":
        actions[:] = 0
        state[:] = 0
        env[:] = 0.0
        q[:, 0, 0] = RMIN * 0.8 * low_p / (1 - GAMMA)
        q[:, 0, 1] = q[:, 0, 0] + RMIN * 0.2 - 1
    elif mode == "high":
        r = RMIN * rho
        actions[:] = 1
        state[:] = 2
        env[:] = 1.0
        q[:, 2, 1] = (r * (0.2 + 0.8 * (1 - low_p)) - 1) / (1 - GAMMA)
        q[:, 2, 0] = q[:, 2, 1] - max(0.02, r * 0.2 - 1)
    return q, actions, state, env


def checks(blocks):
    moments = blocks[:, -3 * WINDOW // BLOCK:].reshape(len(blocks), 3, WINDOW // BLOCK, 2)
    means = moments.mean(axis=2)
    spans = np.quantile(moments, 0.95, axis=2) - np.quantile(moments, 0.05, axis=2)
    drift = np.ptp(means, axis=1)
    amplitude_change = np.ptp(spans, axis=1)
    stable = ((drift < [0.02, 0.02]) & (amplitude_change < [0.04, 0.04])).all(axis=1)
    return stable, drift


def run_grid(side, ratios, seeds, modes):
    neigh = init_neighbor(side * side, side)
    cases = [(rho, mode, seed) for rho in ratios for mode in modes for seed in seeds]
    checkpoints = [start(neigh, *case) for case in cases]
    arrays = [np.stack(part) for part in zip(*checkpoints)]
    upper = np.asarray([RMIN * rho for rho, mode, seed in cases], dtype=float)
    rngs = np.asarray([seed for rho, mode, seed in cases], dtype=np.int64) + 50_000
    blocks = block_run(*arrays, neigh, upper, rngs, RUN)
    sample = list(blocks)
    rounds = np.full(len(cases), RUN)
    for extension in range(1, 3):
        stable, _ = checks(np.stack([h[-3*WINDOW//BLOCK:] for h in sample]))
        ids = np.flatnonzero(~stable)
        if not ids.size:
            break
        fresh = [x[ids].copy() for x in arrays]
        more = block_run(*fresh, neigh, upper[ids], rngs[ids]+extension*100_000, 120_000)
        for x, state in zip(arrays, fresh):
            x[ids] = state
        for i, history in zip(ids, more):
            sample[i] = np.concatenate([sample[i], history])
            rounds[i] += 120_000
        print(f"L={side}: extended {len(ids)} cases to at most {int(rounds.max()):,} rounds", flush=True)

    rows = []
    for (rho, mode, seed), blocks, k in zip(cases, sample, rounds):
        stable, drift = checks(blocks[None, :])
        tail = blocks[-3*WINDOW//BLOCK:]
        f, n = tail.T
        f_lo, f_hi = np.quantile(f, [0.05, 0.95])
        rows.append(dict(side=side, rho=rho, r_min=RMIN, r_max=RMIN*rho, start=mode, seed=seed,
                         rounds=k, stable_windows=bool(stable[0]), fc=f.mean(), n=n.mean(),
                         span_fc=f_hi-f_lo, min_fc=f.min(), max_fc=f.max(),
                         drift_f=drift[0,0], drift_n=drift[0,1]))
    return rows


def summary(rows):
    sides = sorted({row["side"] for row in rows})
    for side in sides:
        print(f"L={side}, window criteria {sum(x['stable_windows'] for x in rows if x['side']==side)}/"
              f"{sum(x['side']==side for x in rows)}")
        ratios = sorted({r["rho"] for r in rows if r["side"] == side})
        for ratio in ratios:
            selected = [r for r in rows if r["side"] == side and r["rho"] == ratio]
            print(f"{ratio:.4f}", " | ".join(
                f"{mode} fc " + ",".join(f"{r['fc']:.3f}" for r in selected if r["start"] == mode) +
                " n " + ",".join(f"{r['n']:.3f}" for r in selected if r["start"] == mode)
                for mode in MODES), flush=True)


if __name__ == "__main__":
    set_num_threads(min(12, config.NUMBA_NUM_THREADS))
    t0 = time.perf_counter()
    print("Starting 50x50 probe", len(RATIO)*len(SEEDS)*len(MODES), "cases", flush=True)
    rows = run_grid(50, RATIO, SEEDS, MODES)
    with (HERE / "ratio_branch_scan.csv").open("w", encoding="utf-8-sig", newline="") as file:
        write = csv.DictWriter(file, fieldnames=list(rows[0]))
        write.writeheader()
        write.writerows(rows)
    summary(rows)
    print(f"Elapsed {time.perf_counter() - t0:.1f} seconds", flush=True)
