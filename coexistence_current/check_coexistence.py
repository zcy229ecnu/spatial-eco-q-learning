"""Assess sustained cooperation–defection coexistence using current greedy preferences."""

import csv
from pathlib import Path
import time

import nbformat
import numpy as np
from numba import config, njit, prange, set_num_threads


HERE = Path(__file__).resolve().parent
BURN = 300_000
WINDOW = 100_000
MEASURE = 3 * WINDOW
BLOCK = 250
EMPTY = np.empty(0, dtype=np.int64)
FRAMES = np.array([50_000, 100_000, 200_000, 300_000], dtype=np.int64)
UPPER = [4., 4.2, 4.4, 4.5, 4.6, 4.7, 4.75, 4.8, 4.9, 5., 8.]
SEEDS = [2026, 2027, 2028]


source = next(cell.source for cell in nbformat.read(
    HERE.parent / "plot_spatial_snapshots.ipynb", as_version=4).cells if cell.cell_type == "code")

for before, after in (
    ("USE_PARALLEL = True", "USE_PARALLEL = False"),
    ("    Max_t, snapshot_times\n):", "    Max_t, snapshot_times, measure\n):"),
    ("    for t in range(Max_t):\n",
     "    preferred_time = np.empty(measure, dtype=np.float64)\n"
     "    times_preferring_c = np.zeros(N, dtype=np.int32)\n"
     "    greedy_snapshots = np.empty((snapshot_count, N), dtype=np.uint8)\n"
     "    first_measured = Max_t - measure\n"
     "    for t in range(Max_t):\n"),
    ("        s2_count = 0\n",
     "        s2_count = 0\n"
     "        preferred = 0\n"
     "        capture = snapshot_idx < snapshot_count and t + 1 == snapshot_times[snapshot_idx]\n"),
    ("            qmax = max(Q[i, sn, 0], Q[i, sn, 1])\n",
     "            if measure > 0 and t >= first_measured:\n"
     "                prefers_c = Q[i, s, 1] > Q[i, s, 0]\n"
     "                preferred += prefers_c\n"
     "                times_preferring_c[i] += prefers_c\n"
     "                if capture:\n"
     "                    greedy_snapshots[snapshot_idx, i] = prefers_c\n"
     "            qmax = max(Q[i, sn, 0], Q[i, sn, 1])\n"),
    ("        env_time[t] = env_sum / N\n",
     "        env_time[t] = env_sum / N\n"
     "        if measure > 0 and t >= first_measured:\n"
     "            preferred_time[t - first_measured] = preferred / N\n"),
    ("    return fc, s0_frac, s2_frac, env_time, action_snapshots, env_snapshots",
     "    return fc, s0_frac, s2_frac, env_time, action_snapshots, env_snapshots, preferred_time, times_preferring_c, greedy_snapshots"),
):
    assert source.count(before) == 1, before
    source = source.replace(before, after, 1)

MODEL = {}
exec(compile(source, "coexistence_model", "exec"), MODEL)
advance = MODEL["advance_at_gamma"]
init_neighbor = MODEL["init_neighbor"]
initialize = MODEL["initialize_branch"]
seed_numba = MODEL["seed_numba"]


def starting_state(neigh, upper, mode, seed):
    np.random.seed(seed)
    q, a, s, n = initialize(neigh, 0.5, seed)
    if mode == "low":
        n[:] = 0
        a[:] = 0
        s[:] = 0
        q[:, 0, 0] = 0.16
        q[:, 0, 1] = -0.04
    elif mode == "high":
        n[:] = 1
        a[:] = 1
        s[:] = 2
        q[:, 2, 1] = (upper * (0.2 + 0.8 * 0.995) - 1) / 0.1
        q[:, 2, 0] = q[:, 2, 1] - max(0.02, upper * 0.2 - 1)
    elif mode == "stripe":
        # The two halves begin in locally learned policies at their own resource levels.
        side = int(np.sqrt(len(neigh)))
        sites = np.arange(len(neigh))
        a[:] = (sites % side < side // 2).astype(np.int32)
        n[:] = a
        s[:] = 2 * a
        groups = np.column_stack([sites, neigh])
        p = 0.005 + 0.99 * a
        r = 4.0 + (upper - 4.0) * n
        shares = r * p[groups].mean(axis=1)
        advantage = r[groups].mean(axis=1) * 0.2 - 1.0
        expected = shares[groups].mean(axis=1) - p + (a - p) * advantage
        q[sites, s, 0] = expected / 0.1 - a * advantage
        q[sites, s, 1] = expected / 0.1 + (1 - a) * advantage
    return q, a, s, n


@njit(parallel=True)
def batch(q, a, s, n, neigh, upper, delta, rng, rounds, keep, frames):
    result = np.empty((len(rng), keep, 3), dtype=np.float32)
    occupancy = np.empty((len(rng), len(neigh)), dtype=np.int32)
    preferences = np.empty((len(rng), len(frames), len(neigh)), dtype=np.uint8)
    environments = np.empty((len(rng), len(frames), len(neigh)), dtype=np.float64)
    for j in prange(len(rng)):
        seed_numba(rng[j])
        f, _, _, env, _, env_maps, pref, count, pref_maps = advance(
            q[j], a[j], s[j], n[j], neigh, 0.9, 1.0, delta[j], 0.0,
            0.01, 0.1, 4.0, upper[j], 1.0, rounds, frames, keep,
        )
        result[j,:,0] = f[rounds-keep:]
        result[j,:,1] = env[rounds-keep:]
        result[j,:,2] = pref
        occupancy[j,:] = count
        preferences[j] = pref_maps
        environments[j] = env_maps
    return result, occupancy, preferences, environments


def diagnostics(trace):
    blocks = trace.reshape(3, WINDOW // BLOCK, BLOCK, 3).mean(axis=2, dtype=np.float64)
    shifts = np.ptp(blocks.mean(1), axis=0)
    q5, q95 = np.quantile(blocks, [.05,.95], axis=1)
    spread_shift = np.ptp(q95-q5, axis=0)
    stable = bool(((shifts < .02) & (spread_shift < .04)).all())
    return stable, shifts


def run(side, cases, name, extensions=2):
    n_site = side * side
    neigh = init_neighbor(n_site, side)
    checkpoints = [starting_state(neigh, upper, mode, seed) for delta, upper, mode, seed in cases]
    start_states = [np.stack(field) for field in zip(*checkpoints)]
    upper = np.array([case[1] for case in cases])
    delta = np.array([case[0] for case in cases])
    rngs = np.array([case[3] + 60_000 for case in cases], dtype=np.int64)
    begin = time.perf_counter()
    print(f"L={side} | {len(cases)} cases; initial {BURN:,}+{MEASURE:,} rounds", flush=True)
    batch(*start_states, neigh, upper, delta, rngs, BURN, 0, EMPTY)
    compact = list(batch(*start_states, neigh, upper, delta, rngs+100_000,
                         MEASURE, MEASURE, FRAMES))
    rounds = np.full(len(cases), BURN+MEASURE, dtype=int)
    print(f"First observation window completed in {time.perf_counter()-begin:.1f}s.", flush=True)
    for k in range(extensions):
        bad = np.flatnonzero([not diagnostics(data)[0] for data in compact[0]])
        if not len(bad):
            break
        print(f"Extending {len(bad)} cases at L={side} by {MEASURE:,} rounds", flush=True)
        local_states = [state[bad].copy() for state in start_states]
        more = batch(*local_states, neigh, upper[bad], delta[bad], rngs[bad]+(k+2)*100_000,
                     MEASURE, MEASURE, FRAMES)
        for state, continuation in zip(start_states, local_states):
            state[bad] = continuation
        for a, result in zip(compact, more):
            a[bad] = result
        rounds[bad] += MEASURE

    rows = []
    traces, occupancy, preferences, env_maps = compact
    for case, trace, occ, steps in zip(cases, traces, occupancy, rounds):
        delta_value, top, mode, seed = case
        g = trace[:,2]
        p05, p95 = np.quantile(g,[.05,.95])
        stable, shifts = diagnostics(trace)
        block_g = g.reshape(-1,BLOCK).mean(1)
        rows.append(dict(side=side, delta=delta_value, r_min=4.0, r_max=top, rho=top/4,
                         start=mode, seed=seed, rounds=int(steps), tail=MEASURE,
                         window_check=stable, fc=trace[:,0].mean(dtype=np.float64),
                         mean_n=trace[:,1].mean(dtype=np.float64), greedy_C=g.mean(dtype=np.float64),
                         greedy_C_p05=p05, greedy_C_p95=p95, greedy_C_min=g.min(), greedy_C_max=g.max(),
                         in_coexistence_band=np.mean((g>=.1)&(g<=.9)), drift_greedy=shifts[2],
                         min_block_greedy=block_g.min(), max_block_greedy=block_g.max(),
                         fraction_mostly_C=np.mean(occ>=.9*MEASURE),
                         fraction_mostly_D=np.mean(occ<=.1*MEASURE)))

    with (HERE/f"{name}.csv").open("w", newline="", encoding="utf-8-sig") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    observed = traces.reshape(len(cases), -1, BLOCK, 3).mean(axis=2, dtype=np.float64)
    np.savez_compressed(HERE/f"{name}_maps.npz", time_blocks=observed,
                        modes=np.array([row["start"] for row in rows]), delta=delta, r_max=upper,
                        seed=np.array([row["seed"] for row in rows]), rounds=rounds, side=side,
                        frame_steps=FRAMES, greedy=preferences, env=env_maps,
                        local_preference=occupancy/MEASURE, measured=MEASURE,
                        column_order=["fc","environment","greedy_C"])
    for (d, r, mode) in dict.fromkeys(c[:3] for c in cases):
        matched = [row for row in rows if (row["delta"],row["r_max"],row["start"])==(d,r,mode)]
        print(f"L {side} delta {d} rmax {r} {mode}", " | ".join(
            f"g {o['greedy_C']:.3f} [{o['greedy_C_p05']:.3f},{o['greedy_C_p95']:.3f}] "
            f"inside {o['in_coexistence_band']:.4f} windows {o['window_check']} "
            f"persistent C/D {o['fraction_mostly_C']:.3f}/{o['fraction_mostly_D']:.3f}"
            for o in matched),flush=True)
    print(f"Completed in {time.perf_counter()-begin:.1f} seconds",flush=True)
    return rows


if __name__ == "__main__":
    set_num_threads(min(12, config.NUMBA_NUM_THREADS))
    cases = [(1.0, upper, "random", seed) for upper in UPPER for seed in SEEDS]
    cases += [(0.1, 4.8, "random", seed) for seed in SEEDS]
    run(50, cases, "coexistence_scan")
