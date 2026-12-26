"""P1 Exp 2: Active ecological state switching via low-theta scan.

Lowers theta from 1.0 down to 0.25 (raising recovery threshold x_c = 1/(1+theta) from 0.50 to 0.80),
so learning-induced cooperation troughs cross the 2/3 and 1/3 discrete Q-state boundaries.
Quantifies S2 <-> S1 <-> S0 transitions, period shifts, and oscillation-induced ecological collapse,
compared directly against fixed-environment (delta=0, n=1) controls.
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
    R_MAX,
    R_MIN,
    SIDE,
    advance_eco_blocks_batch,
    init_neighbor,
    initialize_regime_state,
    late_start,
    measure_eco_trace,
    record_eco_fields_batch,
)


HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "results"

THETA_GRID = (0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 1.0)
LEARNING_PRESETS = (
    ("steady_a01_g01", 0.1, 0.1),
    ("low_g_a01_g09", 0.1, 0.9),
    ("mid_g_a01_g99", 0.1, 0.99),
    ("high_g_a01_g996", 0.1, 0.996),
    ("fast_a05_g996", 0.5, 0.996),
)
DELTAS = (0.1, 0.5)
INIT_MODES = ("high", "random")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=720_000)
    parser.add_argument("--side", type=int, default=SIDE)
    parser.add_argument("--seeds", type=int, nargs="+", default=[2026, 2027, 2028, 2029])
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.smoke:
        args.rounds = 18_000
        args.side = 20
        args.seeds = [2026]
        theta_grid = (0.35, 0.65, 1.0)
        presets = (LEARNING_PRESETS[0], LEARNING_PRESETS[3])
        deltas = (0.1,)
        init_modes = ("high",)
    else:
        theta_grid = THETA_GRID
        presets = LEARNING_PRESETS
        deltas = DELTAS
        init_modes = INIT_MODES

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    neighbors = init_neighbor(args.side * args.side, args.side)
    tail_start = late_start(args.rounds, BLOCK)
    tail_rounds = args.rounds - tail_start

    specs: list[dict] = []
    # Dynamic environment runs
    for preset_name, alpha, gamma in presets:
        for delta in deltas:
            for theta in theta_grid:
                for mode in init_modes:
                    for seed in args.seeds:
                        specs.append(dict(
                            preset=preset_name,
                            alpha=alpha,
                            gamma=gamma,
                            delta=delta,
                            theta=theta,
                            x_c=1.0 / (1.0 + theta),
                            init_mode=mode,
                            seed=seed,
                            is_fixed_env=False,
                        ))
        # Exact fixed-environment reference (delta=0, n=1, init="high")
        for seed in args.seeds:
            specs.append(dict(
                preset=preset_name,
                alpha=alpha,
                gamma=gamma,
                delta=0.0,
                theta=1.0,
                x_c=0.5,
                init_mode="high",
                seed=seed,
                is_fixed_env=True,
            ))

    n_runs = len(specs)
    print(
        f"[Exp 2A] Running {n_runs} low-theta active eco-switching trajectories "
        f"(L={args.side}, rounds={args.rounds:,})...",
        flush=True,
    )
    inits = []
    for sp in specs:
        q, a, s, n = initialize_regime_state(
            neighbors,
            seed=int(sp["seed"]),
            mode=str(sp["init_mode"]),
            r_min=R_MIN,
            r_max=R_MAX,
            gamma=float(sp["gamma"]),
            epsilon=EPSILON,
            cost=COST,
            reverse_feedback=False,
        )
        if sp["is_fixed_env"]:
            n[:] = 1.0
            s[:] = 2
        inits.append((q, a, s, n))

    traces, occ = advance_eco_blocks_batch(
        np.stack([x[0] for x in inits]),
        np.stack([x[1] for x in inits]),
        np.stack([x[2] for x in inits]),
        np.stack([x[3] for x in inits]),
        neighbors,
        np.array([sp["alpha"] for sp in specs], dtype=np.float64),
        np.array([sp["gamma"] for sp in specs], dtype=np.float64),
        np.full(n_runs, EPSILON, dtype=np.float64),
        np.array([sp["theta"] for sp in specs], dtype=np.float64),
        np.array([sp["delta"] for sp in specs], dtype=np.float64),
        np.zeros(n_runs, dtype=np.float64),
        np.full(n_runs, R_MIN, dtype=np.float64),
        np.full(n_runs, R_MAX, dtype=np.float64),
        np.zeros(n_runs, dtype=np.bool_),
        np.zeros(n_runs, dtype=np.bool_),
        np.array([int(sp["seed"]) + 300_000 for sp in specs], dtype=np.int64),
        args.rounds, BLOCK, COST, tail_start,
    )

    rows = []
    for sp, tr, go in zip(specs, traces, occ):
        m = measure_eco_trace(tr, greedy_occ=go, tail_rounds=tail_rounds, block=BLOCK)
        # Active switching indicator: non-collapsed AND non-trivial visits outside S2
        active_switching = bool((not m["eco_collapsed"]) and (m["p_s2_mean"] < 0.99) and (m["switch_rate_mean"] > 1e-4))
        rows.append({**sp, **m, "active_switching": active_switching})

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "theta_coupling_per_seed.csv", index=False)

    grp_cols = ["preset", "alpha", "gamma", "delta", "theta", "x_c", "init_mode", "is_fixed_env"]
    summary = (
        df.groupby(grp_cols, as_index=False)
        .agg(
            n_seeds=("seed", "count"),
            cooperation_mean=("cooperation_mean", "mean"),
            cooperation_mean_sd=("cooperation_mean", "std"),
            cooperation_span=("cooperation_span", "mean"),
            cooperation_min=("cooperation_min", "mean"),
            environment_mean=("environment_mean", "mean"),
            env_span=("env_span", "mean"),
            env_min=("env_min", "mean"),
            p_s0_mean=("p_s0_mean", "mean"),
            p_s1_mean=("p_s1_mean", "mean"),
            p_s2_mean=("p_s2_mean", "mean"),
            switch_rate_mean=("switch_rate_mean", "mean"),
            switch_rate_max=("switch_rate_max", "mean"),
            drops_per_100k=("drops_per_100k", "mean"),
            median_gap_rounds=("median_gap_rounds", "median"),
            spectral_period_rounds=("spectral_period_rounds", "median"),
            spectral_concentration=("spectral_concentration", "mean"),
            fc_env_corr=("fc_env_corr", "mean"),
            loop_area_per_100k=("loop_area_per_100k", "mean"),
            eco_collapsed_frac=("eco_collapsed", "mean"),
            active_switching_frac=("active_switching", "mean"),
            near_periodic_frac=("near_periodic", "mean"),
            window_pass_frac=("window_check", "mean"),
        )
    )
    summary.to_csv(OUT_DIR / "theta_coupling_summary.csv", index=False)
    print(f"[Exp 2A] Completed in {time.perf_counter() - t0:.1f}s.", flush=True)

    # 2) High-resolution exemplars for trajectories, state-switching, and 2D snapshots
    t1 = time.perf_counter()
    ex_cases = [
        ("g996_th100", 0.1, 0.996, 0.1, 1.00, "high"),
        ("g996_th075", 0.1, 0.996, 0.1, 0.75, "high"),
        ("g996_th065", 0.1, 0.996, 0.1, 0.65, "high"),
        ("g996_th055", 0.1, 0.996, 0.1, 0.55, "high"),
        ("g996_th045", 0.1, 0.996, 0.1, 0.45, "high"),
        ("g996_th035", 0.1, 0.996, 0.1, 0.35, "high"),
        ("g996_th025", 0.1, 0.996, 0.1, 0.25, "high"),
        ("g090_th100", 0.1, 0.900, 0.1, 1.00, "high"),
        ("g090_th065", 0.1, 0.900, 0.1, 0.65, "high"),
        ("g090_th055", 0.1, 0.900, 0.1, 0.55, "high"),
        ("g090_th045", 0.1, 0.900, 0.1, 0.45, "high"),
        ("a05_g996_th055", 0.5, 0.996, 0.1, 0.55, "high"),
    ]
    rec_start = ((args.rounds * 3) // 4 // BLOCK) * BLOCK
    inits_e = [
        initialize_regime_state(
            neighbors, 2026, mode=mode, r_min=R_MIN, r_max=R_MAX, gamma=gam,
            epsilon=EPSILON, cost=COST, reverse_feedback=False,
        )
        for _, _, gam, _, _, mode in ex_cases
    ]
    n_ex = len(ex_cases)
    tr_e, counts_e, env_e, _ = record_eco_fields_batch(
        np.stack([x[0] for x in inits_e]),
        np.stack([x[1] for x in inits_e]),
        np.stack([x[2] for x in inits_e]),
        np.stack([x[3] for x in inits_e]),
        neighbors,
        np.array([c[1] for c in ex_cases], dtype=np.float64),
        np.array([c[2] for c in ex_cases], dtype=np.float64),
        np.full(n_ex, EPSILON, dtype=np.float64),
        np.array([c[4] for c in ex_cases], dtype=np.float64),
        np.array([c[3] for c in ex_cases], dtype=np.float64),
        np.zeros(n_ex, dtype=np.float64),
        np.full(n_ex, R_MIN, dtype=np.float64),
        np.full(n_ex, R_MAX, dtype=np.float64),
        np.zeros(n_ex, dtype=np.bool_),
        np.zeros(n_ex, dtype=np.bool_),
        np.full(n_ex, 2026 + 350_000, dtype=np.int64),
        args.rounds, rec_start, BLOCK, COST,
    )
    # Pick snapshot frame at deepest cooperation trough in the recorded window for each exemplar
    trough_coop = np.empty((n_ex, args.side, args.side), dtype=np.float32)
    trough_env = np.empty((n_ex, args.side, args.side), dtype=np.float32)
    for k in range(n_ex):
        fc_rec = counts_e[k].mean(axis=1) / float(BLOCK)
        idx_min = int(np.argmin(fc_rec))
        trough_coop[k] = counts_e[k, idx_min].reshape(args.side, args.side) / float(BLOCK)
        trough_env[k] = env_e[k, idx_min].reshape(args.side, args.side)

    np.savez_compressed(
        OUT_DIR / "theta_exemplars.npz",
        labels=np.array([c[0] for c in ex_cases]),
        alphas=np.array([c[1] for c in ex_cases]),
        gammas=np.array([c[2] for c in ex_cases]),
        deltas=np.array([c[3] for c in ex_cases]),
        thetas=np.array([c[4] for c in ex_cases]),
        side=args.side,
        block=BLOCK,
        rounds=args.rounds,
        rec_start=rec_start,
        traces=tr_e.astype(np.float32),
        trough_coop_map=trough_coop,
        trough_env_map=trough_env,
    )
    print(f"[Exp 2B] Exemplars saved in {time.perf_counter() - t1:.1f}s. Total: {time.perf_counter() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
