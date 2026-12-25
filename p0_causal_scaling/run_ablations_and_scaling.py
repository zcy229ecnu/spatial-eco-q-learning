"""P0-1 Experiment B: Exploration-rate epsilon scan, causal mechanism ablations, and Softmax sweep.

Tests the stale-Q_D hysteresis + bootstrapping noise amplification + spatial contagion mechanism:
1. Epsilon scan: eps in {0.002, 0.005, 0.01, 0.02, 0.05} across 6 representative points spanning
   the high-gamma regime (tau_C > tau_D), crossover regime (1-gamma ~ eps/2), and low-gamma
   myopic regime (gamma = 0, tau_D >> tau_C).
2. Mechanism ablations across 4 flagship points:
   - baseline (delta=0.1, uniform n_0)
   - fixed_env (delta=0, n=1)
   - counterfactual (update BOTH chosen and unchosen action -> removes stale-Q_D lag)
   - softmax_matched (Boltzmann exploration with beta matched to steady-state P(D)=eps/2)
   - async (asynchronous random-sequential single-agent updates)
   - double_q (Double Q-learning at alpha) and double_q_2x (rate-matched at 2*alpha)
   - well_mixed (annealed random-permutation neighbors -> destroys spatial contagion)
   - random_tie (symmetric 50/50 tie breaking when Q_C == Q_D)
3. Softmax inverse-temperature sweep beta in {0.5, 1.0, 2.0, 3.0, 5.0, 8.822, 15.0}
   at (0.1, 0.996) and (0.5, 0.996).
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
    DIFFUSION,
    EPSILON,
    R_MAX,
    R_MIN,
    SEEDS,
    SIDE,
    THETA,
    advance_ablation_batch,
    advance_fixed_env_batch,
    init_neighbor,
    initialize_legacy,
    initialize_state,
    matched_softmax_beta,
    measure_trace,
    timescales,
)
from spatial_eco_pgg.engine import MODE_CODES


HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / "results"

EPSILON_VALUES = (0.002, 0.005, 0.01, 0.02, 0.05)
EPSILON_POINTS = (
    (0.1, 0.996),
    (0.5, 0.996),
    (0.2, 0.99),
    (0.1, 0.95),
    (0.3, 0.7),
    (0.3, 0.0),
)

ABLATION_POINTS = (
    (0.1, 0.996),
    (0.5, 0.996),
    (0.3, 0.0),
    (0.1, 0.9),
)

SOFTMAX_POINTS = (
    (0.1, 0.996),
    (0.5, 0.996),
)
SOFTMAX_BETAS = (0.5, 1.0, 2.0, 3.0, 5.0, round(matched_softmax_beta(EPSILON, R_MAX, COST), 4), 15.0)


def run_epsilon_scan(neighbors: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    t0 = perf_counter()
    # Assign longer runs when epsilon is very small or (alpha=0.1, gamma=0.996) so >= 12+ cycles are observed
    jobs_by_rounds: dict[int, list[tuple[float, float, float, int]]] = {}
    for alpha, gamma in EPSILON_POINTS:
        for eps in EPSILON_VALUES:
            ts = timescales(alpha, gamma, eps)
            est_period = 8.0 * float(ts["tau_slow"])
            if est_period > 80_000:
                rounds = 2_400_000
            elif est_period > 30_000 or (alpha == 0.1 and gamma >= 0.95 and eps <= 0.01):
                rounds = 1_500_000
            else:
                rounds = 900_000
            for seed in SEEDS:
                jobs_by_rounds.setdefault(rounds, []).append((alpha, gamma, eps, int(seed)))

    rows = []
    for rounds, jobs in sorted(jobs_by_rounds.items()):
        t_batch = perf_counter()
        n = len(jobs)
        states = [initialize_state(neighbors, seed, fc0=0.5, env_init="healthy") for _, _, _, seed in jobs]
        q_arr, a_arr, s_arr, e_arr = [np.stack(c) for c in zip(*states)]
        alphas = np.array([j[0] for j in jobs], dtype=np.float64)
        gammas = np.array([j[1] for j in jobs], dtype=np.float64)
        epsilons = np.array([j[2] for j in jobs], dtype=np.float64)
        rng_seeds = np.array([j[3] + 60_000 for j in jobs], dtype=np.int64)

        traces = advance_fixed_env_batch(
            q_arr, a_arr, s_arr, e_arr, neighbors,
            alphas, gammas, epsilons, rng_seeds,
            rounds, BLOCK, R_MAX, COST,
        )
        print(f"[epsilon scan] {n} runs x {rounds:,} rounds in {perf_counter() - t_batch:.1f}s.", flush=True)
        for (alpha, gamma, eps, seed), trace in zip(jobs, traces):
            m = measure_trace(trace, block=BLOCK)
            ts = timescales(alpha, gamma, eps)
            rows.append(dict(
                alpha=alpha, gamma=gamma, epsilon=eps, seed=seed,
                tau_c=float(ts["tau_c"]), tau_d=float(ts["tau_d"]),
                tau_slow=float(ts["tau_slow"]),
                **m,
            ))

    per_seed = pd.DataFrame(rows).sort_values(["alpha", "gamma", "epsilon", "seed"]).reset_index(drop=True)
    summary = (
        per_seed.groupby(["alpha", "gamma", "epsilon"], sort=True)
        .agg(
            seeds=("seed", "size"),
            rounds=("rounds", "min"),
            tau_c=("tau_c", "first"),
            tau_d=("tau_d", "first"),
            tau_slow=("tau_slow", "first"),
            cooperation_mean=("cooperation_mean", "mean"),
            span_mean=("cooperation_span", "mean"),
            span_min=("cooperation_span", "min"),
            span_max=("cooperation_span", "max"),
            drops_per_100k=("drops_per_100k", "mean"),
            period_median=("median_gap_rounds", "median"),
            period_min=("median_gap_rounds", "min"),
            period_max=("median_gap_rounds", "max"),
            gap_cv_median=("gap_cv", "median"),
            spectral_period_median=("spectral_period_rounds", "median"),
            spectral_conc_median=("spectral_concentration", "median"),
            stationary_seeds=("window_check", "sum"),
            near_periodic_seeds=("near_periodic", "sum"),
        )
        .reset_index()
    )
    print(f"[epsilon scan] Total elapsed: {perf_counter() - t0:.1f}s.", flush=True)
    return per_seed, summary


def run_ablations(neighbors: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, np.ndarray]]:
    t0 = perf_counter()
    beta_matched = matched_softmax_beta(EPSILON, R_MAX, COST)
    # Define ablation specifications: (label, mode_name, alpha_mult, beta)
    ablation_specs = [
        ("baseline", "baseline", 1.0, beta_matched),
        ("fixed_env", "fixed_env", 1.0, beta_matched),
        ("counterfactual", "counterfactual", 1.0, beta_matched),
        ("softmax_matched", "softmax", 1.0, beta_matched),
        ("async", "async", 1.0, beta_matched),
        ("double_q", "double_q", 1.0, beta_matched),
        ("double_q_2x", "double_q", 2.0, beta_matched),
        ("well_mixed", "well_mixed", 1.0, beta_matched),
        ("random_tie", "random_tie", 1.0, beta_matched),
    ]

    jobs_by_rounds: dict[int, list[tuple[str, str, float, float, float, float, int]]] = {}
    for alpha, gamma in ABLATION_POINTS:
        rounds = 1_500_000 if (alpha == 0.1 and gamma >= 0.99) else 900_000
        for label, mode_name, a_mult, beta in ablation_specs:
            eff_alpha = min(1.0, alpha * a_mult)
            for seed in SEEDS:
                jobs_by_rounds.setdefault(rounds, []).append(
                    (label, mode_name, alpha, eff_alpha, gamma, beta, int(seed))
                )

    rows = []
    saved_traces: dict[str, np.ndarray] = {}
    for rounds, jobs in sorted(jobs_by_rounds.items()):
        t_batch = perf_counter()
        n = len(jobs)
        states = []
        for label, mode_name, _, _, _, _, seed in jobs:
            if mode_name == "baseline":
                states.append(initialize_legacy(neighbors, seed, fc0=0.5, env_init="uniform"))
            else:
                states.append(initialize_state(neighbors, seed, fc0=0.5, env_init="healthy"))
        q_arr, a_arr, s_arr, e_arr = [np.stack(c) for c in zip(*states)]
        modes = np.array([MODE_CODES[j[1]] for j in jobs], dtype=np.int64)
        eff_alphas = np.array([j[3] for j in jobs], dtype=np.float64)
        gammas = np.array([j[4] for j in jobs], dtype=np.float64)
        epsilons = np.full(n, EPSILON, dtype=np.float64)
        betas = np.array([j[5] for j in jobs], dtype=np.float64)
        rng_seeds = np.array([j[6] + 70_000 for j in jobs], dtype=np.int64)

        traces = advance_ablation_batch(
            q_arr, a_arr, s_arr, e_arr, neighbors,
            modes, eff_alphas, gammas, epsilons, betas, rng_seeds,
            rounds, BLOCK, THETA, DELTA, DIFFUSION, R_MIN, R_MAX, COST,
        )
        print(f"[ablations] {n} runs x {rounds:,} rounds in {perf_counter() - t_batch:.1f}s.", flush=True)
        for (label, mode_name, base_alpha, eff_alpha, gamma, beta, seed), trace in zip(jobs, traces):
            m = measure_trace(trace, block=BLOCK)
            rows.append(dict(
                ablation=label, mode=mode_name, alpha=base_alpha, effective_alpha=eff_alpha,
                gamma=gamma, epsilon=EPSILON, beta=beta if mode_name == "softmax" else np.nan,
                seed=seed, **m,
            ))
            if seed == int(SEEDS[0]) and (base_alpha, gamma) in ((0.1, 0.996), (0.5, 0.996), (0.3, 0.0)):
                key = f"{label}_a{base_alpha:g}_g{gamma:g}"
                saved_traces[key] = trace[-3_000:, 0].astype(np.float32)

    per_seed = pd.DataFrame(rows).sort_values(["alpha", "gamma", "ablation", "seed"]).reset_index(drop=True)
    summary = (
        per_seed.groupby(["alpha", "gamma", "ablation"], sort=True)
        .agg(
            seeds=("seed", "size"),
            rounds=("rounds", "min"),
            cooperation_mean=("cooperation_mean", "mean"),
            cooperation_sd=("cooperation_sd", "mean"),
            span_mean=("cooperation_span", "mean"),
            span_min=("cooperation_span", "min"),
            span_max=("cooperation_span", "max"),
            drops_per_100k=("drops_per_100k", "mean"),
            period_median=("median_gap_rounds", "median"),
            gap_cv_median=("gap_cv", "median"),
            spectral_period_median=("spectral_period_rounds", "median"),
            stationary_seeds=("window_check", "sum"),
            near_periodic_seeds=("near_periodic", "sum"),
        )
        .reset_index()
    )
    print(f"[ablations] Total elapsed: {perf_counter() - t0:.1f}s.", flush=True)
    return per_seed, summary, saved_traces


def run_softmax_sweep(neighbors: np.ndarray) -> pd.DataFrame:
    t0 = perf_counter()
    rounds = 900_000
    jobs = [(a, g, beta, int(seed)) for a, g in SOFTMAX_POINTS for beta in SOFTMAX_BETAS for seed in SEEDS]
    n = len(jobs)
    states = [initialize_state(neighbors, seed, fc0=0.5, env_init="healthy") for _, _, _, seed in jobs]
    q_arr, a_arr, s_arr, e_arr = [np.stack(c) for c in zip(*states)]
    modes = np.full(n, MODE_CODES["softmax"], dtype=np.int64)
    alphas = np.array([j[0] for j in jobs], dtype=np.float64)
    gammas = np.array([j[1] for j in jobs], dtype=np.float64)
    epsilons = np.full(n, EPSILON, dtype=np.float64)
    betas = np.array([j[2] for j in jobs], dtype=np.float64)
    rng_seeds = np.array([j[3] + 80_000 for j in jobs], dtype=np.int64)

    traces = advance_ablation_batch(
        q_arr, a_arr, s_arr, e_arr, neighbors,
        modes, alphas, gammas, epsilons, betas, rng_seeds,
        rounds, BLOCK, THETA, DELTA, DIFFUSION, R_MIN, R_MAX, COST,
    )
    print(f"[softmax sweep] {n} runs x {rounds:,} rounds in {perf_counter() - t0:.1f}s.", flush=True)

    rows = []
    for (alpha, gamma, beta, seed), trace in zip(jobs, traces):
        m = measure_trace(trace, block=BLOCK)
        rows.append(dict(
            alpha=alpha, gamma=gamma, beta=beta,
            plateau_p_defect=1.0 / (1.0 + np.exp(beta * 0.6)),
            seed=seed, **m,
        ))
    per_seed = pd.DataFrame(rows)
    summary = (
        per_seed.groupby(["alpha", "gamma", "beta", "plateau_p_defect"], sort=True)
        .agg(
            seeds=("seed", "size"),
            cooperation_mean=("cooperation_mean", "mean"),
            span_mean=("cooperation_span", "mean"),
            drops_per_100k=("drops_per_100k", "mean"),
            period_median=("median_gap_rounds", "median"),
            stationary_seeds=("window_check", "sum"),
            near_periodic_seeds=("near_periodic", "sum"),
        )
        .reset_index()
    )
    return summary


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

    neighbors = init_neighbor(SIDE * SIDE, SIDE)
    started = perf_counter()

    eps_seed, eps_sum = run_epsilon_scan(neighbors)
    eps_seed.to_csv(RESULTS_DIR / "epsilon_scan_per_seed.csv", index=False, encoding="utf-8-sig")
    eps_sum.to_csv(RESULTS_DIR / "epsilon_scan_summary.csv", index=False, encoding="utf-8-sig")

    abl_seed, abl_sum, saved_traces = run_ablations(neighbors)
    abl_seed.to_csv(RESULTS_DIR / "ablation_per_seed.csv", index=False, encoding="utf-8-sig")
    abl_sum.to_csv(RESULTS_DIR / "ablation_summary.csv", index=False, encoding="utf-8-sig")
    np.savez_compressed(HERE / "ablation_traces.npz", **saved_traces)

    sm_sum = run_softmax_sweep(neighbors)
    sm_sum.to_csv(RESULTS_DIR / "softmax_sweep_summary.csv", index=False, encoding="utf-8-sig")

    print("\n=== Ablation Summary ===", flush=True)
    print(
        abl_sum[["alpha", "gamma", "ablation", "cooperation_mean", "span_mean",
                 "drops_per_100k", "period_median", "near_periodic_seeds"]].to_string(index=False),
        flush=True,
    )
    print("\n=== Softmax Sweep Summary ===", flush=True)
    print(sm_sum.to_string(index=False), flush=True)
    print(f"\nAll P0-1 Experiment B tasks finished in {perf_counter() - started:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
