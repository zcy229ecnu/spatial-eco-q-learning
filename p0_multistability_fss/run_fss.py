"""P0-2 Experiment B: Systematic Finite-Size Scaling (FSS) from L=25 to L=200 (N=625 to 40,000).

Tests the thermodynamic limit L -> infinity across four representative oscillatory regimes:
- (alpha=0.1, gamma=0.996): flagship slow high-gamma global relaxation oscillator
- (alpha=0.5, gamma=0.996): flagship fast high-gamma global relaxation oscillator
- (alpha=0.1, gamma=0.99):  intermediate high-gamma oscillator
- (alpha=0.3, gamma=0.0):   myopic (zero-discount) low-gamma oscillator

Also cross-checks fixed-environment (delta=0, n=1) FSS at (0.5, 0.996) across L=25..200.

Measures for every (point, L, seed):
- Global cooperation amplitude: span (P95 - P5), sigma_global, mean cooperation, period T(L)
- Local site oscillation amplitude sigma_local and synchronization ratio sigma_global / sigma_local
- Kuramoto spatial phase coherence R(L)
- Isotropic spatial autocorrelation C(r) and correlation length xi(L) (both raw and connected)
- Topological defect (vortex/spiral) count and density per 10,000 sites, torus winding, wave speed v
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd
from numba import config, set_num_threads

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spatial_eco_pgg import (
    BLOCK,
    COST,
    DELTA,
    EPSILON,
    R_MAX,
    R_MIN,
    THETA,
    classify_spatial_attractor,
    init_neighbor,
    initialize_state,
    local_field,
    measure_trace,
    record_spatial_fields_batch,
    spatial_autocorrelation,
)


HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / "results"

FSS_LATTICES = (25, 50, 75, 100, 150, 200)

# (alpha, gamma, delta, env_init, rounds_by_L, record_window_rounds)
FSS_POINTS = (
    (0.1, 0.996, DELTA, "uniform",
     {25: 900_000, 50: 900_000, 75: 900_000, 100: 750_000, 150: 600_000, 200: 540_000},
     120_000),
    (0.5, 0.996, DELTA, "uniform",
     {25: 900_000, 50: 900_000, 75: 600_000, 100: 450_000, 150: 360_000, 200: 300_000},
     30_000),
    (0.1, 0.99,  DELTA, "uniform",
     {25: 900_000, 50: 900_000, 75: 750_000, 100: 600_000, 150: 540_000, 200: 450_000},
     90_000),
    (0.3, 0.0,   DELTA, "uniform",
     {25: 900_000, 50: 900_000, 75: 600_000, 100: 450_000, 150: 360_000, 200: 300_000},
     30_000),
    (0.5, 0.996, 0.0,   "healthy",
     {25: 600_000, 50: 600_000, 75: 450_000, 100: 450_000, 150: 360_000, 200: 300_000},
     30_000),
)

SEEDS_BY_L = {
    25:  np.arange(2026, 2032, dtype=np.int64),  # 6 seeds
    50:  np.arange(2026, 2032, dtype=np.int64),  # 6 seeds
    75:  np.arange(2026, 2032, dtype=np.int64),  # 6 seeds
    100: np.arange(2026, 2031, dtype=np.int64),  # 5 seeds
    150: np.arange(2026, 2030, dtype=np.int64),  # 4 seeds
    200: np.arange(2026, 2030, dtype=np.int64),  # 4 seeds
}


def run_lattice_size(side: int) -> tuple[list[dict], list[dict], dict[str, np.ndarray]]:
    """Run all FSS points at a given lattice side L in batched parallel calls."""
    neighbors = init_neighbor(side * side, side)
    seeds = SEEDS_BY_L[side]

    # Group jobs by (total_rounds, record_window) so Numba prange runs them in one batch
    groups: dict[tuple[int, int], list[tuple[float, float, float, str, int]]] = {}
    for alpha, gamma, delta, env_init, rounds_map, rec_win in FSS_POINTS:
        total_rounds = rounds_map[side]
        for s in seeds:
            groups.setdefault((total_rounds, rec_win), []).append((alpha, gamma, delta, env_init, int(s)))

    rows = []
    corr_rows = []
    snapshots: dict[str, np.ndarray] = {}

    for (total_rounds, rec_win), jobs in sorted(groups.items()):
        t0 = perf_counter()
        n = len(jobs)
        states = [initialize_state(neighbors, s, fc0=0.5, env_init=env_init) for _, _, _, env_init, s in jobs]
        q_arr, a_arr, s_arr, e_arr = [np.stack(c) for c in zip(*states)]
        alphas = np.array([j[0] for j in jobs], dtype=np.float64)
        gammas = np.array([j[1] for j in jobs], dtype=np.float64)
        epsilons = np.full(n, EPSILON, dtype=np.float64)
        deltas = np.array([j[2] for j in jobs], dtype=np.float64)
        rng_seeds = np.array([j[4] + 90_000 + 100 * side for j in jobs], dtype=np.int64)
        rec_start = total_rounds - rec_win

        traces, counts = record_spatial_fields_batch(
            q_arr, a_arr, s_arr, e_arr, neighbors,
            alphas, gammas, epsilons, deltas, rng_seeds,
            total_rounds, rec_start, BLOCK, THETA, R_MIN, R_MAX, COST,
        )
        print(
            f"[FSS L={side:3d}] {n:2d} runs x {total_rounds:,} rounds (rec {rec_win:,}) "
            f"in {perf_counter() - t0:.1f}s.",
            flush=True,
        )

        rec_blocks = counts.shape[1]
        # Accumulate C(r) per (alpha, gamma, delta) across seeds
        cr_accum: dict[tuple[float, float, float], list[np.ndarray]] = {}

        for i, (alpha, gamma, delta, env_init, seed) in enumerate(jobs):
            trace = traces[i]
            m = measure_trace(trace, block=BLOCK)
            field = local_field(counts[i], side, BLOCK, sigma=1.0)
            global_win = trace[-rec_blocks:, 0]
            sp = classify_spatial_attractor(field, global_win, block=BLOCK)
            r_bins, c_r = spatial_autocorrelation(field)
            cr_accum.setdefault((alpha, gamma, delta), []).append(c_r)

            rows.append(dict(
                L=side, N=side * side, alpha=alpha, gamma=gamma,
                delta=delta, env_init=env_init, seed=seed,
                record_window_rounds=rec_win,
                **m,
                **sp,
            ))

            # Save representative late snapshots (trough + mid-decline + 2 frames + late trace) for seed 2026
            if seed == int(seeds[0]) and delta > 0.0:
                tag = f"L{side}_a{alpha:g}_g{gamma:g}"
                trough_i = int(np.argmin(global_win))
                snapshots[f"trough__{tag}"] = counts[i, trough_i].reshape(side, side)
                snapshots[f"mid__{tag}"] = counts[i, rec_blocks // 2].reshape(side, side)
                snapshots[f"last__{tag}"] = counts[i, -1].reshape(side, side)
                snapshots[f"fc__{tag}"] = trace[-2_400:, 0].astype(np.float32)

        for (alpha, gamma, delta), cr_list in cr_accum.items():
            mean_cr = np.mean(cr_list, axis=0)
            sd_cr = np.std(cr_list, axis=0)
            for r, (mu, sd) in enumerate(zip(mean_cr, sd_cr)):
                corr_rows.append(dict(L=side, alpha=alpha, gamma=gamma, delta=delta, r=r, c_mean=float(mu), c_sd=float(sd)))

    return rows, corr_rows, snapshots


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    default_threads = min(
        int(os.environ.get("SLURM_CPUS_PER_TASK", "32")),
        config.NUMBA_NUM_THREADS,
    )
    parser.add_argument("--threads", type=int, default=default_threads)
    args = parser.parse_args()
    set_num_threads(args.threads)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    started = perf_counter()
    all_rows = []
    all_corr = []
    all_snaps: dict[str, np.ndarray] = {}

    for side in FSS_LATTICES:
        rows, corr_rows, snaps = run_lattice_size(side)
        all_rows.extend(rows)
        all_corr.extend(corr_rows)
        all_snaps.update(snaps)

    per_seed = pd.DataFrame(all_rows).sort_values(["delta", "alpha", "gamma", "L", "seed"]).reset_index(drop=True)
    corr_df = pd.DataFrame(all_corr).sort_values(["delta", "alpha", "gamma", "L", "r"]).reset_index(drop=True)

    summary = (
        per_seed.groupby(["alpha", "gamma", "delta", "L", "N"], sort=True)
        .agg(
            seeds=("seed", "size"),
            rounds=("rounds", "min"),
            cooperation_mean=("cooperation_mean", "mean"),
            span_mean=("cooperation_span", "mean"),
            span_sd=("cooperation_span", "std"),
            sigma_global_mean=("sigma_global", "mean"),
            sigma_global_sd=("sigma_global", "std"),
            sigma_local_mean=("sigma_local", "mean"),
            sync_ratio_mean=("sync_ratio", "mean"),
            sync_ratio_sd=("sync_ratio", "std"),
            coherence_mean=("coherence_median", "mean"),
            coherence_sd=("coherence_median", "std"),
            xi_1e_mean=("xi_1e", "mean"),
            xi_1e_sd=("xi_1e", "std"),
            xi_conn_1e_mean=("xi_conn_1e", "mean"),
            xi_conn_1e_sd=("xi_conn_1e", "std"),
            defect_count_mean=("qualified_windings_mean", "mean"),
            defect_density_mean=("defect_density_per_10k", "mean"),
            global_period_median=("median_gap_rounds", "median"),
            local_period_median=("t_local_rounds", "median"),
            wave_speed_median=("wave_speed_sites_per_round", "median"),
            stationary_seeds=("window_check", "sum"),
            near_periodic_seeds=("near_periodic", "sum"),
        )
        .reset_index()
    )

    per_seed.to_csv(RESULTS_DIR / "fss_per_seed.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(RESULTS_DIR / "fss_summary.csv", index=False, encoding="utf-8-sig")
    corr_df.to_csv(RESULTS_DIR / "fss_spatial_autocorrelation.csv", index=False, encoding="utf-8-sig")
    np.savez_compressed(HERE / "fss_snapshots.npz", **all_snaps)

    print("\n=== Finite-Size Scaling Summary ===", flush=True)
    cols = [
        "alpha", "gamma", "delta", "L", "span_mean", "sigma_global_mean",
        "sigma_local_mean", "sync_ratio_mean", "coherence_mean",
        "xi_1e_mean", "xi_conn_1e_mean", "defect_density_mean", "local_period_median",
    ]
    print(summary[cols].round(4).to_string(index=False), flush=True)
    print(f"\nFSS study complete in {perf_counter() - started:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
