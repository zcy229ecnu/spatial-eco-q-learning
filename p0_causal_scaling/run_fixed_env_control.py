"""P0-1 Experiment A: Fixed-environment control (delta=0, n=1) across key (alpha, gamma) slices.

Runs alpha in {0.05, 0.1, 0.2, 0.3, 0.5} x all 16 reference gamma values x 3 seeds (2026..2028)
with identical initial Q and action draws as the reference scan, but locking the environment to
n = 1 (healthy state S_2, delta = 0). Compares every cell 1:1 against reference/parameter_summary.csv.
"""

from __future__ import annotations

import argparse
from itertools import product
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
    EPSILON,
    GAMMAS,
    R_MAX,
    SEEDS,
    SIDE,
    advance_fixed_env_batch,
    init_neighbor,
    initialize_legacy,
    measure_trace,
)


HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / "results"
REFERENCE_SUMMARY = ROOT / "reference" / "parameter_summary.csv"
REFERENCE_PER_SEED = ROOT / "reference" / "per_seed_results.csv"
CONTROL_ALPHAS = (0.05, 0.1, 0.2, 0.3, 0.5)
BASE_ROUNDS = 900_000
EXTENDED_ROUNDS = 1_800_000
SAMPLE_POINTS = ((0.1, 0.9), (0.1, 0.996), (0.5, 0.996), (0.3, 0.0))


def aggregate_runs(runs: pd.DataFrame) -> pd.DataFrame:
    grouped = runs.groupby(["alpha", "gamma"], sort=True)
    cells = grouped.agg(
        seeds=("seed", "size"),
        rounds=("rounds", "min"),
        observed_rounds=("observed_rounds", "min"),
        cooperation_mean=("cooperation_mean", "mean"),
        cooperation_seed_min=("cooperation_mean", "min"),
        cooperation_seed_max=("cooperation_mean", "max"),
        span_mean=("cooperation_span", "mean"),
        span_seed_min=("cooperation_span", "min"),
        span_seed_max=("cooperation_span", "max"),
        drops_per_100k=("drops_per_100k", "mean"),
        environment_mean=("environment_mean", "mean"),
        stationary_seeds=("window_check", "sum"),
        recurring_seeds=("recurring", "sum"),
        near_periodic_seeds=("near_periodic", "sum"),
        spectral_period_median=("spectral_period_rounds", "median"),
    )
    periodic = runs[runs["near_periodic"] & runs["window_check"]]
    periods = periodic.groupby(["alpha", "gamma"])["median_gap_rounds"].agg(
        period_median="median",
        period_seed_min="min",
        period_seed_max="max",
        checked_periodic_seeds="size",
    )
    cells = cells.join(periods)
    cells["checked_periodic_seeds"] = cells["checked_periodic_seeds"].fillna(0).astype(int)
    return cells.reset_index()


def target_rounds_for(ref_summary: pd.DataFrame) -> dict[tuple[float, float], int]:
    """Match reference rounds up to 1.8M (ensuring >= 10+ late cycles even for slow high-gamma points)."""
    targets = {}
    for row in ref_summary.itertuples():
        key = (float(row.alpha), float(row.gamma))
        if key[0] in CONTROL_ALPHAS:
            targets[key] = EXTENDED_ROUNDS if int(row.rounds) >= EXTENDED_ROUNDS else BASE_ROUNDS
    return targets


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

    ref_summary = pd.read_csv(REFERENCE_SUMMARY)
    targets = target_rounds_for(ref_summary)
    points = [(a, g) for a, g in product(CONTROL_ALPHAS, GAMMAS)]

    neighbors = init_neighbor(SIDE * SIDE, SIDE)
    started = perf_counter()

    # Group points by target rounds for clean parallel batch execution
    by_rounds: dict[int, list[tuple[float, float]]] = {}
    for pt in points:
        by_rounds.setdefault(targets[pt], []).append(pt)

    rows = []
    saved_sample_traces: dict[str, np.ndarray] = {}

    for target_rounds, group_pts in sorted(by_rounds.items()):
        t0 = perf_counter()
        n_pts = len(group_pts)
        work = [(a, g, int(seed)) for a, g in group_pts for seed in SEEDS]
        n_runs = len(work)
        states = [initialize_legacy(neighbors, seed, fc0=0.5, env_init="healthy") for _, _, seed in work]
        q_arr, act_arr, st_arr, env_arr = [np.stack(col) for col in zip(*states)]
        alphas_arr = np.array([w[0] for w in work], dtype=np.float64)
        gammas_arr = np.array([w[1] for w in work], dtype=np.float64)
        eps_arr = np.full(n_runs, EPSILON, dtype=np.float64)
        rng_seeds = np.array([w[2] + 50_000 for w in work], dtype=np.int64)

        traces = advance_fixed_env_batch(
            q_arr, act_arr, st_arr, env_arr, neighbors,
            alphas_arr, gammas_arr, eps_arr, rng_seeds,
            target_rounds, BLOCK, R_MAX, COST,
        )
        assert np.all(traces[:, :, 1] == 1.0)
        elapsed = perf_counter() - t0
        print(
            f"Completed {n_pts} points ({n_runs} runs) x {target_rounds:,} rounds in {elapsed:.1f}s.",
            flush=True,
        )

        for (alpha, gamma, seed), trace in zip(work, traces):
            metrics = measure_trace(trace, block=BLOCK)
            rows.append(dict(alpha=alpha, gamma=gamma, seed=seed, delta=0.0, env_init="healthy", **metrics))
            if (alpha, gamma) in SAMPLE_POINTS and seed == int(SEEDS[0]):
                saved_sample_traces[f"a{alpha:g}_g{gamma:g}_s{seed}"] = trace[-4_000:, 0].astype(np.float32)

    runs_df = pd.DataFrame(rows).sort_values(["alpha", "gamma", "seed"]).reset_index(drop=True)
    summary_df = aggregate_runs(runs_df)

    # 1:1 comparison against reference baseline (delta = 0.1, uniform n_0)
    ref_slice = ref_summary[ref_summary["alpha"].isin(CONTROL_ALPHAS)].copy()
    comp = ref_slice.merge(
        summary_df,
        on=["alpha", "gamma"],
        suffixes=("_baseline", "_fixed_env"),
    )
    comp["delta_cooperation_mean"] = comp["cooperation_mean_fixed_env"] - comp["cooperation_mean_baseline"]
    comp["delta_span_mean"] = comp["span_mean_fixed_env"] - comp["span_mean_baseline"]
    comp["delta_drops_per_100k"] = comp["drops_per_100k_fixed_env"] - comp["drops_per_100k_baseline"]
    comp["period_ratio_fixed_over_base"] = comp["period_median_fixed_env"] / comp["period_median_baseline"]

    runs_df.to_csv(RESULTS_DIR / "fixed_env_per_seed.csv", index=False, encoding="utf-8-sig")
    summary_df.to_csv(RESULTS_DIR / "fixed_env_summary.csv", index=False, encoding="utf-8-sig")
    comp.to_csv(RESULTS_DIR / "fixed_env_vs_baseline.csv", index=False, encoding="utf-8-sig")
    np.savez_compressed(HERE / "fixed_env_sample_traces.npz", **saved_sample_traces)

    # Print key quantitative comparison summary
    valid_per = comp.dropna(subset=["period_median_baseline", "period_median_fixed_env"])
    # Exclude multistable gamma=0.999 and (0.3, 0.996) where individual seed attractor branches differ
    unimodal_per = valid_per[(valid_per["gamma"] < 0.999) & ~((valid_per["alpha"] == 0.3) & (valid_per["gamma"] == 0.996))]
    r_fc = np.corrcoef(comp["cooperation_mean_baseline"], comp["cooperation_mean_fixed_env"])[0, 1]
    r_span = np.corrcoef(comp["span_mean_baseline"], comp["span_mean_fixed_env"])[0, 1]
    r_drops = np.corrcoef(comp["drops_per_100k_baseline"], comp["drops_per_100k_fixed_env"])[0, 1]
    print(f"\n=== Fixed-env (delta=0, n=1) vs Baseline (delta=0.1) across {len(comp)} cells ===", flush=True)
    print(f"Pearson r: mean_fc={r_fc:.6f}, span={r_span:.6f}, drops_per_100k={r_drops:.6f}", flush=True)
    print(
        f"Max |delta mean_fc| (non-multistable gamma<0.999, excl 0.3/0.996): "
        f"{comp[(comp['gamma']<0.999) & ~((comp['alpha']==0.3)&(comp['gamma']==0.996))]['delta_cooperation_mean'].abs().max():.5f}",
        flush=True,
    )
    print(
        f"Unimodal periodic cells ({len(unimodal_per)}): period ratio fixed/base median="
        f"{unimodal_per['period_ratio_fixed_over_base'].median():.4f} "
        f"[{unimodal_per['period_ratio_fixed_over_base'].min():.4f}, "
        f"{unimodal_per['period_ratio_fixed_over_base'].max():.4f}]",
        flush=True,
    )
    print(f"Stationary seeds: {int(runs_df['window_check'].sum())}/{len(runs_df)}", flush=True)
    print(f"Total elapsed: {perf_counter() - started:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
