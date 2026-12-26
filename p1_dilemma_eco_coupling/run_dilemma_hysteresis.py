"""P1 Exp 1: Social dilemma coexistence, hysteresis, and gamma-dependence (r_max <= 5.2).

Unifies and extends ratio_transition_current/, coexistence_current/, rmax_rise_current/,
and delta1_current/ inside the unified spatial_eco_pgg framework.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from spatial_eco_pgg import (
    BLOCK,
    COST,
    EPSILON,
    R_MIN,
    SIDE,
    THETA,
    advance_eco_blocks_batch,
    init_neighbor,
    initialize_regime_state,
    late_start,
    measure_eco_trace,
    record_eco_fields_batch,
)


HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "results"

R_MAX_GRID = (
    4.0, 4.2, 4.4, 4.5, 4.6, 4.65, 4.7, 4.75, 4.8, 4.85,
    4.9, 4.95, 5.0, 5.1, 5.2, 6.0, 8.0,
)
DELTAS = (0.1, 1.0)
INIT_MODES = ("low", "random", "high", "stripe")
GAMMA_SCAN_GAMMAS = (0.0, 0.5, 0.9, 0.99, 0.996)
GAMMA_SCAN_RMAX = (4.4, 4.7, 4.8, 4.9, 5.0, 5.2, 8.0)


def run_batch_specs(
    neighbors: np.ndarray,
    specs: list[dict],
    rounds: int,
    block: int,
) -> tuple[np.ndarray, np.ndarray]:
    n_runs = len(specs)
    tail_start = late_start(rounds, block)
    inits = [
        initialize_regime_state(
            neighbors,
            seed=int(sp["seed"]),
            mode=str(sp["init_mode"]),
            r_min=float(sp["r_min"]),
            r_max=float(sp["r_max"]),
            gamma=float(sp["gamma"]),
            epsilon=EPSILON,
            cost=COST,
            reverse_feedback=False,
        )
        for sp in specs
    ]
    q = np.stack([x[0] for x in inits])
    actions = np.stack([x[1] for x in inits])
    states = np.stack([x[2] for x in inits])
    env = np.stack([x[3] for x in inits])

    traces, greedy_occ = advance_eco_blocks_batch(
        q, actions, states, env, neighbors,
        np.array([sp["alpha"] for sp in specs], dtype=np.float64),
        np.array([sp["gamma"] for sp in specs], dtype=np.float64),
        np.full(n_runs, EPSILON, dtype=np.float64),
        np.array([sp["theta"] for sp in specs], dtype=np.float64),
        np.array([sp["delta"] for sp in specs], dtype=np.float64),
        np.zeros(n_runs, dtype=np.float64),
        np.array([sp["r_min"] for sp in specs], dtype=np.float64),
        np.array([sp["r_max"] for sp in specs], dtype=np.float64),
        np.zeros(n_runs, dtype=np.bool_),
        np.zeros(n_runs, dtype=np.bool_),
        np.array([int(sp["seed"]) + 100_000 for sp in specs], dtype=np.int64),
        rounds, block, COST, tail_start,
    )
    return traces, greedy_occ


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=720_000)
    parser.add_argument("--side", type=int, default=SIDE)
    parser.add_argument("--seeds", type=int, nargs="+", default=[2026, 2027, 2028])
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.smoke:
        args.rounds = 18_000
        args.side = 20
        args.seeds = [2026]
        r_max_grid = (4.4, 4.8, 5.0, 8.0)
        gamma_scan_gammas = (0.0, 0.9, 0.996)
        gamma_scan_rmax = (4.8, 5.0, 8.0)
    else:
        r_max_grid = R_MAX_GRID
        gamma_scan_gammas = GAMMA_SCAN_GAMMAS
        gamma_scan_rmax = GAMMA_SCAN_RMAX

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    neighbors = init_neighbor(args.side * args.side, args.side)
    tail_rounds = args.rounds - late_start(args.rounds, BLOCK)

    # 1) Hysteresis & Coexistence scan at (alpha=0.1, gamma=0.9)
    specs_hyst: list[dict] = []
    for delta in DELTAS:
        for r_max in r_max_grid:
            for mode in INIT_MODES:
                for seed in args.seeds:
                    specs_hyst.append(dict(
                        sweep="hysteresis_g09",
                        side=args.side,
                        alpha=0.1,
                        gamma=0.9,
                        theta=THETA,
                        delta=delta,
                        r_min=R_MIN,
                        r_max=r_max,
                        rho=r_max / R_MIN,
                        init_mode=mode,
                        seed=seed,
                    ))

    print(
        f"[Exp 1A] Running {len(specs_hyst)} dilemma hysteresis trajectories "
        f"(L={args.side}, rounds={args.rounds:,})...",
        flush=True,
    )
    traces_h, occ_h = run_batch_specs(neighbors, specs_hyst, args.rounds, BLOCK)
    rows_h = []
    for sp, tr, occ in zip(specs_hyst, traces_h, occ_h):
        m = measure_eco_trace(tr, greedy_occ=occ, tail_rounds=tail_rounds, block=BLOCK)
        rows_h.append({**sp, **m})
    df_h = pd.DataFrame(rows_h)
    df_h.to_csv(OUT_DIR / "dilemma_hysteresis_per_seed.csv", index=False)

    num_cols = [
        "cooperation_mean", "cooperation_sd", "cooperation_span",
        "environment_mean", "env_span",
        "p_s0_mean", "p_s1_mean", "p_s2_mean", "switch_rate_mean",
        "greedy_c_mean", "greedy_c_span", "in_coexistence_band",
        "fraction_mostly_c", "fraction_mostly_d", "fraction_switching_pref",
        "drops_per_100k", "spectral_period_rounds", "fc_env_corr",
    ]
    grp_cols = ["delta", "r_min", "r_max", "rho", "init_mode", "alpha", "gamma"]
    agg_h = (
        df_h.groupby(grp_cols, as_index=False)[num_cols]
        .agg(["mean", "std"])
    )
    agg_h.columns = [
        f"{c[0]}_{c[1]}" if c[1] else c[0] for c in agg_h.columns
    ]
    # Add window pass fraction and collapse fraction
    flags_h = (
        df_h.groupby(grp_cols, as_index=False)
        .agg(
            n_seeds=("seed", "count"),
            window_pass_frac=("window_check", "mean"),
            eco_collapsed_frac=("eco_collapsed", "mean"),
            near_periodic_frac=("near_periodic", "mean"),
        )
    )
    df_h_sum = flags_h.merge(agg_h, on=grp_cols)
    df_h_sum.to_csv(OUT_DIR / "dilemma_hysteresis_summary.csv", index=False)
    print(f"[Exp 1A] Completed in {time.perf_counter() - t0:.1f}s.", flush=True)

    # 2) Gamma dependence inside strict social dilemma (delta=1.0, alpha=0.1)
    t1 = time.perf_counter()
    specs_g: list[dict] = []
    for gamma in gamma_scan_gammas:
        for r_max in gamma_scan_rmax:
            for mode in ("random", "high"):
                for seed in args.seeds:
                    specs_g.append(dict(
                        sweep="dilemma_gamma_scan",
                        side=args.side,
                        alpha=0.1,
                        gamma=gamma,
                        theta=THETA,
                        delta=1.0,
                        r_min=R_MIN,
                        r_max=r_max,
                        rho=r_max / R_MIN,
                        init_mode=mode,
                        seed=seed,
                    ))

    print(
        f"[Exp 1B] Running {len(specs_g)} dilemma gamma-scan trajectories...",
        flush=True,
    )
    traces_g, occ_g = run_batch_specs(neighbors, specs_g, args.rounds, BLOCK)
    rows_g = []
    for sp, tr, occ in zip(specs_g, traces_g, occ_g):
        m = measure_eco_trace(tr, greedy_occ=occ, tail_rounds=tail_rounds, block=BLOCK)
        rows_g.append({**sp, **m})
    df_g = pd.DataFrame(rows_g)
    df_g.to_csv(OUT_DIR / "dilemma_gamma_scan_per_seed.csv", index=False)
    df_g_sum = (
        df_g.groupby(["gamma", "r_max", "rho", "init_mode"], as_index=False)
        .agg(
            n_seeds=("seed", "count"),
            cooperation_mean=("cooperation_mean", "mean"),
            cooperation_sd=("cooperation_mean", "std"),
            cooperation_span=("cooperation_span", "mean"),
            environment_mean=("environment_mean", "mean"),
            greedy_c_mean=("greedy_c_mean", "mean"),
            in_coexistence_band=("in_coexistence_band", "mean"),
            fraction_mostly_c=("fraction_mostly_c", "mean"),
            fraction_mostly_d=("fraction_mostly_d", "mean"),
            switch_rate_mean=("switch_rate_mean", "mean"),
            drops_per_100k=("drops_per_100k", "mean"),
            eco_collapsed_frac=("eco_collapsed", "mean"),
            window_pass_frac=("window_check", "mean"),
        )
    )
    df_g_sum.to_csv(OUT_DIR / "dilemma_gamma_scan_summary.csv", index=False)
    print(f"[Exp 1B] Completed in {time.perf_counter() - t1:.1f}s.", flush=True)

    # 3) High-resolution spatial coexistence exemplars (seed=2026)
    t2 = time.perf_counter()
    ex_cases = [
        ("d1_rm460_rand", 1.0, 4.6, 0.9, "random"),
        ("d1_rm475_rand", 1.0, 4.75, 0.9, "random"),
        ("d1_rm480_rand", 1.0, 4.8, 0.9, "random"),
        ("d1_rm490_rand", 1.0, 4.9, 0.9, "random"),
        ("d1_rm500_rand", 1.0, 5.0, 0.9, "random"),
        ("d1_rm480_low", 1.0, 4.8, 0.9, "low"),
        ("d1_rm480_high", 1.0, 4.8, 0.9, "high"),
        ("d1_rm480_stripe", 1.0, 4.8, 0.9, "stripe"),
        ("d01_rm480_rand", 0.1, 4.8, 0.9, "random"),
        ("d1_rm480_g996", 1.0, 4.8, 0.996, "random"),
    ]
    rec_start = (args.rounds * 3) // 4
    rec_start = (rec_start // BLOCK) * BLOCK
    rec_rounds = args.rounds - rec_start
    inits_e = [
        initialize_regime_state(
            neighbors, 2026, mode=mode, r_min=R_MIN, r_max=rmax, gamma=gam,
            epsilon=EPSILON, cost=COST, reverse_feedback=False,
        )
        for _, _, rmax, gam, mode in ex_cases
    ]
    n_ex = len(ex_cases)
    tr_e, counts_e, env_e, occ_e = record_eco_fields_batch(
        np.stack([x[0] for x in inits_e]),
        np.stack([x[1] for x in inits_e]),
        np.stack([x[2] for x in inits_e]),
        np.stack([x[3] for x in inits_e]),
        neighbors,
        np.full(n_ex, 0.1, dtype=np.float64),
        np.array([c[3] for c in ex_cases], dtype=np.float64),
        np.full(n_ex, EPSILON, dtype=np.float64),
        np.full(n_ex, THETA, dtype=np.float64),
        np.array([c[1] for c in ex_cases], dtype=np.float64),
        np.zeros(n_ex, dtype=np.float64),
        np.full(n_ex, R_MIN, dtype=np.float64),
        np.array([c[2] for c in ex_cases], dtype=np.float64),
        np.zeros(n_ex, dtype=np.bool_),
        np.zeros(n_ex, dtype=np.bool_),
        np.full(n_ex, 2026 + 200_000, dtype=np.int64),
        args.rounds, rec_start, BLOCK, COST,
    )
    # Save compact last-frame cooperation & env maps plus persistent greedy-C occupancy map
    np.savez_compressed(
        OUT_DIR / "dilemma_coexistence_exemplars.npz",
        labels=np.array([c[0] for c in ex_cases]),
        deltas=np.array([c[1] for c in ex_cases]),
        r_maxs=np.array([c[2] for c in ex_cases]),
        gammas=np.array([c[3] for c in ex_cases]),
        init_modes=np.array([c[4] for c in ex_cases]),
        side=args.side,
        block=BLOCK,
        rounds=args.rounds,
        rec_start=rec_start,
        traces=tr_e.astype(np.float32),
        final_coop_map=(counts_e[:, -1, :].reshape(n_ex, args.side, args.side) / float(BLOCK)).astype(np.float32),
        mean_coop_map=(counts_e.mean(axis=1).reshape(n_ex, args.side, args.side) / float(BLOCK)).astype(np.float32),
        final_env_map=env_e[:, -1, :].reshape(n_ex, args.side, args.side).astype(np.float32),
        mean_env_map=env_e.mean(axis=1).reshape(n_ex, args.side, args.side).astype(np.float32),
        greedy_occ_map=(occ_e.reshape(n_ex, args.side, args.side) / float(rec_rounds)).astype(np.float32),
    )
    print(f"[Exp 1C] Exemplars saved in {time.perf_counter() - t2:.1f}s. Total: {time.perf_counter() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
