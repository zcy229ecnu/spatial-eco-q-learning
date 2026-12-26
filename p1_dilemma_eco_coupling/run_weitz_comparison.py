"""P1 Exp 4: Weitz reverse-feedback eco-oscillations vs positive-feedback Q-learning oscillations.

Contrasts three distinct mechanisms across (alpha, gamma), delta, r_min, theta, and counterfactual
full-action updates:
  1) Positive feedback, fixed env (delta=0, n=1): pure Q-learning stale-Q_D oscillations
  2) Positive feedback, active eco-coupling (low theta=0.55, delta=0.1): learning-driven eco-switching
  3) Weitz reverse feedback (r(n) = r_max - (r_max - r_min)*n): negative eco-feedback limit cycles
Demonstrates clean dynamical & causal criteria separating the two oscillation classes.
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
    SIDE,
    advance_eco_blocks_batch,
    classify_spatial_attractor,
    init_neighbor,
    initialize_regime_state,
    late_start,
    local_field,
    measure_eco_trace,
    record_eco_fields_batch,
)


HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "results"

AG_GRID = (
    (0.1, 0.0),
    (0.1, 0.1),
    (0.1, 0.5),
    (0.1, 0.9),
    (0.1, 0.99),
    (0.1, 0.996),
    (0.5, 0.0),
    (0.5, 0.996),
)
WEITZ_DELTAS = (0.01, 0.05, 0.1, 0.3)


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
        ag_grid = ((0.1, 0.0), (0.1, 0.9), (0.1, 0.996))
        weitz_deltas = (0.05, 0.1)
    else:
        ag_grid = AG_GRID
        weitz_deltas = WEITZ_DELTAS

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    neighbors = init_neighbor(args.side * args.side, args.side)
    tail_start = late_start(args.rounds, BLOCK)
    tail_rounds = args.rounds - tail_start

    specs: list[dict] = []

    # 1) Weitz reverse feedback across (alpha, gamma) x delta (std Q)
    for alpha, gamma in ag_grid:
        for delta in weitz_deltas:
            for seed in args.seeds:
                specs.append(dict(
                    mechanism="weitz_reverse",
                    update="standard",
                    alpha=alpha, gamma=gamma, theta=1.0, delta=delta,
                    r_min=2.0, r_max=R_MAX, reverse_feedback=True,
                    counterfactual=False, init_mode="random", seed=seed,
                ))

    # 2) Causal discriminator: counterfactual full-action update across all 3 mechanisms
    for alpha, gamma in ag_grid:
        for seed in args.seeds:
            # Pure learning fixed env (std + cf)
            for cf, upd in ((False, "standard"), (True, "counterfactual")):
                specs.append(dict(
                    mechanism="pure_learning_fixed_env",
                    update=upd,
                    alpha=alpha, gamma=gamma, theta=1.0, delta=0.0,
                    r_min=4.0, r_max=R_MAX, reverse_feedback=False,
                    counterfactual=cf, init_mode="high", seed=seed,
                ))
            # Positive feedback active eco-coupling (theta=0.55, delta=0.1, std + cf)
            for cf, upd in ((False, "standard"), (True, "counterfactual")):
                specs.append(dict(
                    mechanism="pos_active_low_theta",
                    update=upd,
                    alpha=alpha, gamma=gamma, theta=0.55, delta=0.1,
                    r_min=4.0, r_max=R_MAX, reverse_feedback=False,
                    counterfactual=cf, init_mode="high", seed=seed,
                ))
            # Weitz reverse feedback counterfactual (delta=0.1)
            specs.append(dict(
                mechanism="weitz_reverse",
                update="counterfactual",
                alpha=alpha, gamma=gamma, theta=1.0, delta=0.1,
                r_min=2.0, r_max=R_MAX, reverse_feedback=True,
                counterfactual=True, init_mode="random", seed=seed,
            ))

    # 3) Weitz sensitivity to r_min in {3.0, 4.0} and theta in {0.5, 2.0}
    for gamma in (0.0, 0.9, 0.996):
        for r_min, theta in ((3.0, 1.0), (4.0, 1.0), (2.0, 0.5), (2.0, 2.0)):
            for seed in args.seeds:
                specs.append(dict(
                    mechanism="weitz_sensitivity",
                    update="standard",
                    alpha=0.1, gamma=gamma, theta=theta, delta=0.1,
                    r_min=r_min, r_max=R_MAX, reverse_feedback=True,
                    counterfactual=False, init_mode="random", seed=seed,
                ))

    n_runs = len(specs)
    print(
        f"[Exp 4A] Running {n_runs} Weitz vs positive-feedback trajectories "
        f"(L={args.side}, rounds={args.rounds:,})...",
        flush=True,
    )
    inits = []
    for sp in specs:
        q, a, s, n = initialize_regime_state(
            neighbors, int(sp["seed"]), mode=str(sp["init_mode"]),
            r_min=float(sp["r_min"]), r_max=float(sp["r_max"]),
            gamma=float(sp["gamma"]), epsilon=EPSILON, cost=COST,
            reverse_feedback=bool(sp["reverse_feedback"]),
        )
        if sp["mechanism"] == "pure_learning_fixed_env":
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
        np.array([sp["r_min"] for sp in specs], dtype=np.float64),
        np.array([sp["r_max"] for sp in specs], dtype=np.float64),
        np.array([sp["reverse_feedback"] for sp in specs], dtype=np.bool_),
        np.array([sp["counterfactual"] for sp in specs], dtype=np.bool_),
        np.array([int(sp["seed"]) + 500_000 for sp in specs], dtype=np.int64),
        args.rounds, BLOCK, COST, tail_start,
    )

    rows = []
    for sp, tr, go in zip(specs, traces, occ):
        m = measure_eco_trace(tr, greedy_occ=go, tail_rounds=tail_rounds, block=BLOCK)
        rows.append({**sp, **m})
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "weitz_comparison_per_seed.csv", index=False)

    grp_cols = ["mechanism", "update", "alpha", "gamma", "theta", "delta", "r_min", "r_max"]
    summary = (
        df.groupby(grp_cols, as_index=False)
        .agg(
            n_seeds=("seed", "count"),
            cooperation_mean=("cooperation_mean", "mean"),
            cooperation_span=("cooperation_span", "mean"),
            cooperation_span_sd=("cooperation_span", "std"),
            environment_mean=("environment_mean", "mean"),
            env_span=("env_span", "mean"),
            env_span_sd=("env_span", "std"),
            p_s0_mean=("p_s0_mean", "mean"),
            p_s1_mean=("p_s1_mean", "mean"),
            p_s2_mean=("p_s2_mean", "mean"),
            switch_rate_mean=("switch_rate_mean", "mean"),
            drops_per_100k=("drops_per_100k", "mean"),
            spectral_period_rounds=("spectral_period_rounds", "median"),
            env_spectral_period_rounds=("env_spectral_period_rounds", "median"),
            spectral_concentration=("spectral_concentration", "mean"),
            env_spectral_concentration=("env_spectral_concentration", "mean"),
            fc_env_corr=("fc_env_corr", "mean"),
            loop_area_per_100k=("loop_area_per_100k", "mean"),
            loop_area_per_cycle=("loop_area_per_cycle", "median"),
            eco_collapsed_frac=("eco_collapsed", "mean"),
            near_periodic_frac=("near_periodic", "mean"),
        )
    )
    summary.to_csv(OUT_DIR / "weitz_comparison_summary.csv", index=False)
    print(f"[Exp 4A] Completed in {time.perf_counter() - t0:.1f}s.", flush=True)

    # 2) High-resolution exemplars with 2D spatial fields & phase portraits
    t1 = time.perf_counter()
    ex_cases = [
        # label, alpha, gamma, theta, delta, r_min, r_max, rev, cf, init_mode
        ("pure_q_g996", 0.1, 0.996, 1.0, 0.0, 4.0, 8.0, False, False, "high"),
        ("pure_q_g996_cf", 0.1, 0.996, 1.0, 0.0, 4.0, 8.0, False, True, "high"),
        ("pos_lowth_g996", 0.1, 0.996, 0.55, 0.1, 4.0, 8.0, False, False, "high"),
        ("pos_lowth_g996_cf", 0.1, 0.996, 0.55, 0.1, 4.0, 8.0, False, True, "high"),
        ("weitz_g000", 0.1, 0.0, 1.0, 0.1, 2.0, 8.0, True, False, "random"),
        ("weitz_g000_cf", 0.1, 0.0, 1.0, 0.1, 2.0, 8.0, True, True, "random"),
        ("weitz_g900", 0.1, 0.9, 1.0, 0.1, 2.0, 8.0, True, False, "random"),
        ("weitz_g996", 0.1, 0.996, 1.0, 0.1, 2.0, 8.0, True, False, "random"),
        ("weitz_g996_cf", 0.1, 0.996, 1.0, 0.1, 2.0, 8.0, True, True, "random"),
        ("weitz_slow_d001", 0.1, 0.9, 1.0, 0.01, 2.0, 8.0, True, False, "random"),
    ]
    rec_start = ((args.rounds * 3) // 4 // BLOCK) * BLOCK
    rec_rounds = args.rounds - rec_start
    n_ex = len(ex_cases)
    inits_e = []
    for _, _, gam, _, del_v, r_min, r_max, rev, _, mode in ex_cases:
        q, a, s, n = initialize_regime_state(
            neighbors, 2026, mode=mode, r_min=r_min, r_max=r_max, gamma=gam,
            epsilon=EPSILON, cost=COST, reverse_feedback=rev,
        )
        if del_v == 0.0:
            n[:] = 1.0
            s[:] = 2
        inits_e.append((q, a, s, n))

    tr_e, cnt_e, env_e, occ_e = record_eco_fields_batch(
        np.stack([x[0] for x in inits_e]),
        np.stack([x[1] for x in inits_e]),
        np.stack([x[2] for x in inits_e]),
        np.stack([x[3] for x in inits_e]),
        neighbors,
        np.array([c[1] for c in ex_cases], dtype=np.float64),
        np.array([c[2] for c in ex_cases], dtype=np.float64),
        np.full(n_ex, EPSILON, dtype=np.float64),
        np.array([c[3] for c in ex_cases], dtype=np.float64),
        np.array([c[4] for c in ex_cases], dtype=np.float64),
        np.zeros(n_ex, dtype=np.float64),
        np.array([c[5] for c in ex_cases], dtype=np.float64),
        np.array([c[6] for c in ex_cases], dtype=np.float64),
        np.array([c[7] for c in ex_cases], dtype=np.bool_),
        np.array([c[8] for c in ex_cases], dtype=np.bool_),
        np.full(n_ex, 2026 + 550_000, dtype=np.int64),
        args.rounds, rec_start, BLOCK, COST,
    )

    crit_rows = []
    snap_coop = np.empty((n_ex, args.side, args.side), dtype=np.float32)
    snap_env = np.empty((n_ex, args.side, args.side), dtype=np.float32)
    for k, c in enumerate(ex_cases):
        eco_m = measure_eco_trace(tr_e[k], greedy_occ=occ_e[k], tail_rounds=rec_rounds, block=BLOCK)
        c_field = local_field(cnt_e[k], side=args.side, scale=BLOCK, sigma=1.0)
        global_fc = cnt_e[k].mean(axis=1) / float(BLOCK)
        sp_m = classify_spatial_attractor(c_field, global_fc, block=BLOCK)
        crit_rows.append(dict(
            label=c[0], alpha=c[1], gamma=c[2], theta=c[3], delta=c[4],
            r_min=c[5], r_max=c[6], reverse_feedback=c[7], counterfactual=c[8],
            cooperation_mean=eco_m["cooperation_mean"],
            cooperation_span=eco_m["cooperation_span"],
            environment_mean=eco_m["environment_mean"],
            env_span=eco_m["env_span"],
            p_s0_mean=eco_m["p_s0_mean"],
            p_s1_mean=eco_m["p_s1_mean"],
            p_s2_mean=eco_m["p_s2_mean"],
            switch_rate_mean=eco_m["switch_rate_mean"],
            spectral_period_rounds=eco_m["spectral_period_rounds"],
            env_spectral_period_rounds=eco_m["env_spectral_period_rounds"],
            fc_env_corr=eco_m["fc_env_corr"],
            loop_area_per_100k=eco_m["loop_area_per_100k"],
            loop_area_per_cycle=eco_m["loop_area_per_cycle"],
            coherence_median=sp_m["coherence_median"],
            xi_conn_1e=sp_m["xi_conn_1e"],
            attractor_class=sp_m["attractor_class"],
        ))
        idx_snap = int(np.argmin(global_fc))
        snap_coop[k] = cnt_e[k, idx_snap].reshape(args.side, args.side) / float(BLOCK)
        snap_env[k] = env_e[k, idx_snap].reshape(args.side, args.side)

    pd.DataFrame(crit_rows).to_csv(OUT_DIR / "dual_mechanism_criteria.csv", index=False)
    np.savez_compressed(
        OUT_DIR / "weitz_exemplars.npz",
        labels=np.array([c[0] for c in ex_cases]),
        side=args.side, block=BLOCK, rounds=args.rounds, rec_start=rec_start,
        traces=tr_e.astype(np.float32),
        snap_coop=snap_coop,
        snap_env=snap_env,
    )
    print(f"[Exp 4B] Exemplars & criteria saved in {time.perf_counter() - t1:.1f}s. Total: {time.perf_counter() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
