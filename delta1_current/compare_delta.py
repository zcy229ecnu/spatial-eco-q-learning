"""Compare environmental step sizes in the current spatial public-goods game."""

import csv
from pathlib import Path
import time

import nbformat
import numpy as np
from numba import config, njit, prange, set_num_threads
from scipy.signal import detrend, find_peaks, periodogram


HERE = Path(__file__).resolve().parent
NOTEBOOK = HERE.parent / "plot_spatial_snapshots.ipynb"
N = 2500
L = 50
SEEDS = np.arange(2026, 2034)
ROUNDS = 900_000
TAIL = 450_000
BLOCK = 250
EMPTY = np.empty(0, dtype=np.int64)

notebook = nbformat.read(NOTEBOOK, as_version=4)
source = next(cell.source for cell in notebook.cells if cell.cell_type == "code")
for before, after in (
    ("USE_PARALLEL = True", "USE_PARALLEL = False"),
    ("    for t in range(Max_t):\n", "    switch_time = np.empty(Max_t, dtype=np.float64)\n    for t in range(Max_t):\n"),
    ("        s2_count = 0\n", "        s2_count = 0\n        switch_count = 0\n"),
    ("            state[i] = sn\n", "            switch_count += (sn != s)\n            state[i] = sn\n"),
    ("        env_time[t] = env_sum / N\n",
     "        env_time[t] = env_sum / N\n        switch_time[t] = switch_count / N\n"),
    ("    return fc, s0_frac, s2_frac, env_time, action_snapshots, env_snapshots",
     "    return fc, s0_frac, s2_frac, env_time, action_snapshots, env_snapshots, switch_time"),
):
    assert source.count(before) == 1, before
    source = source.replace(before, after, 1)

MODEL = {}
exec(compile(source, str(NOTEBOOK), "exec"), MODEL)
advance = MODEL["advance_at_gamma"]
initialize = MODEL["initialize_branch"]
init_neighbor = MODEL["init_neighbor"]
seed_numba = MODEL["seed_numba"]


def initial_state(neigh, upper, mode, seed):
    np.random.seed(seed)
    q, actions, state, env = initialize(neigh, 0.5, seed)
    if mode == "low":
        actions[:] = 0
        state[:] = 0
        env[:] = 0.0
        q[:, 0, 0] = 4.0 * 0.8 * 0.005 / 0.1
        q[:, 0, 1] = q[:, 0, 0] - 0.2
    elif mode == "high":
        actions[:] = 1
        state[:] = 2
        env[:] = 1.0
        q[:, 2, 1] = (upper * (0.2 + 0.8 * 0.995) - 1) / 0.1
        q[:, 2, 0] = q[:, 2, 1] - max(0.02, upper * 0.2 - 1)
    return q, actions, state, env


@njit(parallel=True)
def run_batch(q, actions, state, env, neigh, upper, delta, seeds, rounds, keep):
    traces = np.empty((len(seeds), keep, 5), dtype=np.float32)
    for j in prange(len(seeds)):
        seed_numba(seeds[j])
        fc, s0, s2, mean_env, _, _, switches = advance(
            q[j], actions[j], state[j], env[j], neigh,
            0.9, 1.0, delta[j], 0.0, 0.01, 0.1, 4.0, upper[j], 1.0, rounds, EMPTY,
        )
        idx = rounds - keep
        traces[j, :, 0] = fc[idx:]
        traces[j, :, 1] = mean_env[idx:]
        traces[j, :, 2] = s0[idx:]
        traces[j, :, 3] = s2[idx:]
        traces[j, :, 4] = switches[idx:]
    return traces


def compute(cases, rounds, keep):
    neigh = init_neighbor(N, L)
    initial = [initial_state(neigh, 4.0 * rho, mode, seed) for _, rho, mode, seed in cases]
    configs = np.array([(delta, 4.0*rho, seed+50_000) for delta, rho, _, seed in cases])
    traces = run_batch(*[np.stack(column) for column in zip(*initial)], neigh,
                       configs[:, 1].copy(), configs[:, 0].copy(),
                       configs[:, 2].astype(np.int64), rounds, keep)
    return traces


def periodicity(values, scale):
    panels = np.split(values.astype(np.float64), 3)
    strongest, concentration = [], []
    for part in panels:
        f, power = periodogram(detrend(part, type="linear"), fs=1/scale, window="hann")
        selected = (f > 0) & (f >= 3/(scale*len(part))) & (f <= 1/(4*scale))
        band = power[selected]
        index = band.argmax()
        strongest.append(1.0 / f[selected][index])
        concentration.append(float(band[index] / max(band.sum(), 1e-30)))
    typical = np.median(strongest)
    consistent = (
        np.max(np.abs(np.array(strongest)/typical-1.0)) <= 0.25
        and min(concentration) >= 0.12
    )
    return bool(consistent), float(typical), float(min(concentration))


def summarize(cases, traces, rounds, file_name):
    rows = []
    for (delta, rho, mode, seed), trace in zip(cases, traces):
        sampled = trace.reshape(-1, BLOCK, 5).mean(axis=1, dtype=np.float64)
        fc = sampled[:, 0]
        env = sampled[:, 1]
        times, _ = find_peaks(-fc, prominence=0.10, distance=2_000//BLOCK)
        gaps = np.diff(times) * BLOCK
        raw = trace.astype(np.float64)
        windows = np.stack(np.split(sampled, 3))
        means = windows[:, :, :2].mean(axis=1)
        spread = np.quantile(windows[:,:,:2], .95, axis=1) - np.quantile(windows[:,:,:2], .05, axis=1)
        pass_windows = bool(((np.ptp(means, axis=0) <= .02)
                            & (np.ptp(spread, axis=0) <= .04)).all())
        repeat_c, cycle_c, concentration_c = periodicity(fc, BLOCK)
        repeat_n, cycle_n, concentration_n = periodicity(env, BLOCK)
        fast_c, fast_cycle_c, fast_pc = periodicity(raw[:,0], 1)
        fast_n, fast_cycle_n, fast_pn = periodicity(raw[:,1], 1)
        rows.append(dict(
            delta=delta, rho=rho, init=mode, seed=seed, rounds=rounds, observed=len(trace),
            fc=float(fc.mean()), env=float(env.mean()), fc_min=float(raw[:,0].min()),
            fc_max=float(raw[:,0].max()), env_min=float(raw[:,1].min()), env_max=float(raw[:,1].max()),
            fc_block_min=float(fc.min()), fc_block_max=float(fc.max()),
            fc_span=float(np.quantile(fc,.95)-np.quantile(fc,.05)),
            env_block_min=float(env.min()), env_block_max=float(env.max()),
            env_span=float(np.quantile(env,.95)-np.quantile(env,.05)),
            dip_count=len(times), gap_median=float(np.median(gaps)) if gaps.size else "",
            crisis_mean=float(raw[:,2].mean()), healthy_mean=float(raw[:,3].mean()),
            switch_mean=float(raw[:,4].mean()), switch_peak=float(raw[:,4].max()),
            repeat_c=repeat_c, cycle_c=cycle_c, concentration_c=concentration_c,
            repeat_n=repeat_n, cycle_n=cycle_n, concentration_n=concentration_n,
            fast_repeat_c=fast_c, fast_cycle_c=fast_cycle_c, fast_concentration_c=fast_pc,
            fast_repeat_n=fast_n, fast_cycle_n=fast_cycle_n, fast_concentration_n=fast_pn,
            pass_windows=pass_windows,
        ))
    with (HERE/file_name).open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main():
    set_num_threads(min(12, config.NUMBA_NUM_THREADS))
    started = time.perf_counter()
    cases = [(d, 2.0, "random", int(seed)) for d in (0.1, 1.0) for seed in SEEDS]
    print(f"Starting {len(cases)} matched trajectories of {ROUNDS:,} rounds at rho=2.", flush=True)
    traces = compute(cases, ROUNDS, TAIL)
    rows = summarize(cases, traces, ROUNDS, "delta_rho2_summary.csv")
    np.savez_compressed(HERE/"delta_rho2_traces.npz", traces=traces, delta=[x[0] for x in cases],
                        seed=[x[3] for x in cases], rounds=ROUNDS, observed=TAIL,
                        columns=["fc","mean_environment","crisis","healthy","state_switch"])
    for row in rows:
        print(f"delta {row['delta']:.1f} seed {row['seed']} "
              f"fc {row['fc']:.4f} n {row['env']:.4f} "
              f"min(fc,n) {row['fc_min']:.4f},{row['env_min']:.4f} "
              f"switch {row['switch_mean']:.6f} drops {row['dip_count']} "
              f"windows {row['pass_windows']}", flush=True)
    del traces
    print(f"Matched runs completed after {time.perf_counter()-started:.1f} s.", flush=True)

    # Check the earlier transition interval and two ratios farther into the cooperative branch.
    cases = [(1.0, rho, mode, seed) for rho in (1.25, 1.27, 1.30, 1.4, 1.6)
             for mode in ("random", "high") for seed in (2026, 2027, 2028)]
    print(f"Checking {len(cases)} neighboring rho cases for delta=1.", flush=True)
    data = compute(cases, 420_000, 180_000)
    rows = summarize(cases, data, 420_000, "delta1_ratio_check.csv")
    for rho in (1.25, 1.27, 1.30, 1.4, 1.6):
        for mode in ("random", "high"):
            matched = [r for r in rows if r["rho"] == rho and r["init"] == mode]
            print(f"rho {rho:.2f} {mode}: "
                  + ", ".join(f"{r['fc']:.4f} n {r['env']:.4f} drops {r['dip_count']}"
                              for r in matched), flush=True)
    print(f"Finished after {time.perf_counter()-started:.1f} s.", flush=True)


if __name__ == "__main__":
    main()
