"""P1 Exp 3: Spatial environmental diffusion D > 0 across eco-coupled regimes.

Scans D in {0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2} across:
  1) Active eco-coupling oscillations (alpha=0.1, gamma=0.996, theta=0.55)
  2) Fast-learning spatial waves + active eco-coupling (alpha=0.5, gamma=0.996, theta=0.65)
  3) Social dilemma spatial coexistence (alpha=0.1, gamma=0.9, delta=1.0, r_max=4.8)
  4) Weitz reverse-feedback eco-oscillation (alpha=0.1, gamma=0.9, r_min=2, r_max=8, reverse=True)
Also measures diffusion shift of the ecological tipping threshold theta_c(D) and verifies
correlation-length scaling xi(D) at L=100.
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
    SIDE,
    advance_eco_blocks_batch,
    classify_spatial_attractor,
    correlation_length,
    init_neighbor,
    initialize_regime_state,
    late_start,
    local_field,
    measure_eco_trace,
    record_eco_fields_batch,
    structure_factor_2d,
)


HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "results"

D_GRID = (0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2)
REGIMES = (
    # name, alpha, gamma, theta, delta, r_min, r_max, reverse, init_mode
    ("active_osc_a01", 0.1, 0.996, 0.55, 0.1, 4.0, 8.0, False, "high"),
    ("active_osc_a05", 0.5, 0.996, 0.65, 0.1, 4.0, 8.0, False, "high"),
    ("dilemma_coex", 0.1, 0.9, 1.0, 1.0, 4.0, 4.8, False, "random"),
    ("weitz_osc", 0.1, 0.9, 1.0, 0.1, 2.0, 8.0, True, "random"),
)
COLLAPSE_THETAS = (0.30, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.75)
COLLAPSE_DS = (0.0, 0.02, 0.1, 0.2)


def analyze_spatial_run(
    tr: np.ndarray,
    counts: np.ndarray,
    env_f: np.ndarray,
    occ: np.ndarray,
    side: int,
    rec_rounds: int,
    block: int,
) -> dict:
    eco_m = measure_eco_trace(tr, greedy_occ=occ, tail_rounds=rec_rounds, block=block)
    c_field = local_field(counts, side=side, scale=block, sigma=1.0)
    e_field = env_f.reshape(-1, side, side).astype(np.float32)
    global_fc = counts.mean(axis=1) / float(block)

    sp_c = classify_spatial_attractor(c_field, global_fc, block=block)
    ec_corr = correlation_length(e_field)
    ec_sf = structure_factor_2d(e_field)

    return {
        **eco_m,
        **sp_c,
        "env_xi_1e": ec_corr["xi_1e"],
        "env_xi_int": ec_corr["xi_int"],
        "env_xi_conn_1e": ec_corr["xi_conn_1e"],
        "env_xi_conn_int": ec_corr["xi_conn_int"],
        "env_sigma_global": ec_corr["sigma_global"],
        "env_sigma_local": ec_corr["sigma_local"],
        "env_sync_ratio": ec_corr["sync_ratio"],
        "env_wavelength_sites": ec_sf["wavelength_sites"],
        "env_k_peak_share": ec_sf["k_peak_share"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=720_000)
    parser.add_argument("--side", type=int, default=SIDE)
    parser.add_argument("--seeds", type=int, nargs="+", default=[2026, 2027, 2028, 2029, 2030])
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--only-l100", action="store_true")
    args = parser.parse_args()

    if args.smoke:
        args.rounds = 18_000
        args.side = 20
        args.seeds = [2026]
        d_grid = (0.0, 0.05, 0.2)
        collapse_thetas = (0.40, 0.55, 0.75)
        collapse_ds = (0.0, 0.1)
        l100_side = 30
        l100_rounds = 18_000
        l100_seeds = [2026]
    else:
        d_grid = D_GRID
        collapse_thetas = COLLAPSE_THETAS
        collapse_ds = COLLAPSE_DS
        l100_side = 100
        l100_rounds = 450_000
        l100_seeds = [2026, 2027, 2028]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    neighbors = init_neighbor(args.side * args.side, args.side)
    rec_start = ((args.rounds * 5) // 8 // BLOCK) * BLOCK
    rec_rounds = args.rounds - rec_start

    # 1) Multi-regime D scan with full 2D spatial diagnostics
    if not args.only_l100:
        rows_d = []
        exemplar_store: dict[str, np.ndarray] = {}
        snap_ds = {0.0, 0.02, 0.1, 0.2} if not args.smoke else {0.0, 0.05, 0.2}

        for rname, alpha, gamma, theta, delta, r_min, r_max, rev, init_mode in REGIMES:
            t_reg = time.perf_counter()
            specs = [
                dict(
                    regime_name=rname, alpha=alpha, gamma=gamma, theta=theta, delta=delta,
                    r_min=r_min, r_max=r_max, reverse_feedback=rev, init_mode=init_mode,
                    diffusion=d_val, seed=seed, side=args.side,
                )
                for d_val in d_grid
                for seed in args.seeds
            ]
            n_runs = len(specs)
            print(
                f"[Exp 3A:{rname}] Running {n_runs} diffusion runs (L={args.side}, rounds={args.rounds:,})...",
                flush=True,
            )
            inits = [
                initialize_regime_state(
                    neighbors, int(sp["seed"]), mode=init_mode,
                    r_min=r_min, r_max=r_max, gamma=gamma,
                    epsilon=EPSILON, cost=COST, reverse_feedback=rev,
                )
                for sp in specs
            ]
            traces, counts, env_f, occ = record_eco_fields_batch(
                np.stack([x[0] for x in inits]),
                np.stack([x[1] for x in inits]),
                np.stack([x[2] for x in inits]),
                np.stack([x[3] for x in inits]),
                neighbors,
                np.full(n_runs, alpha, dtype=np.float64),
                np.full(n_runs, gamma, dtype=np.float64),
                np.full(n_runs, EPSILON, dtype=np.float64),
                np.full(n_runs, theta, dtype=np.float64),
                np.full(n_runs, delta, dtype=np.float64),
                np.array([sp["diffusion"] for sp in specs], dtype=np.float64),
                np.full(n_runs, r_min, dtype=np.float64),
                np.full(n_runs, r_max, dtype=np.float64),
                np.full(n_runs, rev, dtype=np.bool_),
                np.zeros(n_runs, dtype=np.bool_),
                np.array([int(sp["seed"]) + 400_000 for sp in specs], dtype=np.int64),
                args.rounds, rec_start, BLOCK, COST,
            )
            for k, sp in enumerate(specs):
                diag = analyze_spatial_run(traces[k], counts[k], env_f[k], occ[k], args.side, rec_rounds, BLOCK)
                rows_d.append({**sp, **diag})
                if sp["seed"] == args.seeds[0] and sp["diffusion"] in snap_ds:
                    tag = f"{rname}_D{str(sp['diffusion']).replace('.', 'p')}"
                    fc_rec = counts[k].mean(axis=1) / float(BLOCK)
                    idx_frame = int(np.argmin(fc_rec)) if rname != "dilemma_coex" else -1
                    exemplar_store[f"{tag}_coop"] = (
                        counts[k, idx_frame].reshape(args.side, args.side) / float(BLOCK)
                    ).astype(np.float32)
                    exemplar_store[f"{tag}_env"] = (
                        env_f[k, idx_frame].reshape(args.side, args.side)
                    ).astype(np.float32)
                    exemplar_store[f"{tag}_trace"] = traces[k].astype(np.float32)
            del traces, counts, env_f, occ
            print(f"[Exp 3A:{rname}] Finished in {time.perf_counter() - t_reg:.1f}s.", flush=True)

        df_d = pd.DataFrame(rows_d)
        df_d.to_csv(OUT_DIR / "diffusion_scan_per_seed.csv", index=False)

        num_cols = [
            "cooperation_mean", "cooperation_span", "environment_mean", "env_span",
            "p_s0_mean", "p_s1_mean", "p_s2_mean", "switch_rate_mean",
            "greedy_c_mean", "in_coexistence_band", "fraction_mostly_c", "fraction_mostly_d",
            "spectral_period_rounds", "t_local_rounds", "coherence_median",
            "defect_density_per_10k", "wave_speed_sites_per_round",
            "xi_1e", "xi_conn_1e", "sync_ratio",
            "env_xi_1e", "env_xi_conn_1e", "env_sync_ratio", "env_sigma_local",
            "wavelength_sites", "eco_collapsed",
        ]
        df_d_sum = (
            df_d.groupby(["regime_name", "diffusion"], as_index=False)[num_cols]
            .agg(["mean", "std"])
        )
        df_d_sum.columns = [f"{c[0]}_{c[1]}" if c[1] else c[0] for c in df_d_sum.columns]
        df_d_sum.to_csv(OUT_DIR / "diffusion_scan_summary.csv", index=False)

        np.savez_compressed(
            OUT_DIR / "diffusion_exemplars.npz",
            side=args.side, block=BLOCK, rounds=args.rounds, rec_start=rec_start,
            **exemplar_store,
        )

        # 2) Diffusion shift of ecological collapse threshold theta_c(D)
        t2 = time.perf_counter()
        c_specs = [
            dict(theta=th, x_c=1.0 / (1.0 + th), diffusion=d_val, seed=seed)
            for d_val in collapse_ds
            for th in collapse_thetas
            for seed in args.seeds
        ]
        n_c = len(c_specs)
        print(f"[Exp 3B] Running {n_c} theta_c(D) collapse-threshold runs...", flush=True)
        c_inits = [
            initialize_regime_state(
                neighbors, int(sp["seed"]), mode="high",
                r_min=4.0, r_max=8.0, gamma=0.996, epsilon=EPSILON, cost=COST, reverse_feedback=False,
            )
            for sp in c_specs
        ]
        c_tail = late_start(args.rounds, BLOCK)
        c_traces, c_occ = advance_eco_blocks_batch(
            np.stack([x[0] for x in c_inits]),
            np.stack([x[1] for x in c_inits]),
            np.stack([x[2] for x in c_inits]),
            np.stack([x[3] for x in c_inits]),
            neighbors,
            np.full(n_c, 0.1, dtype=np.float64),
            np.full(n_c, 0.996, dtype=np.float64),
            np.full(n_c, EPSILON, dtype=np.float64),
            np.array([sp["theta"] for sp in c_specs], dtype=np.float64),
            np.full(n_c, 0.1, dtype=np.float64),
            np.array([sp["diffusion"] for sp in c_specs], dtype=np.float64),
            np.full(n_c, 4.0, dtype=np.float64),
            np.full(n_c, 8.0, dtype=np.float64),
            np.zeros(n_c, dtype=np.bool_),
            np.zeros(n_c, dtype=np.bool_),
            np.array([int(sp["seed"]) + 450_000 for sp in c_specs], dtype=np.int64),
            args.rounds, BLOCK, COST, c_tail,
        )
        c_rows = []
        for sp, tr, go in zip(c_specs, c_traces, c_occ):
            m = measure_eco_trace(tr, greedy_occ=go, tail_rounds=args.rounds - c_tail, block=BLOCK)
            c_rows.append({**sp, **m})
        df_c = pd.DataFrame(c_rows)
        df_c_sum = (
            df_c.groupby(["diffusion", "theta", "x_c"], as_index=False)
            .agg(
                n_seeds=("seed", "count"),
                cooperation_mean=("cooperation_mean", "mean"),
                cooperation_span=("cooperation_span", "mean"),
                environment_mean=("environment_mean", "mean"),
                env_span=("env_span", "mean"),
                p_s0_mean=("p_s0_mean", "mean"),
                p_s1_mean=("p_s1_mean", "mean"),
                p_s2_mean=("p_s2_mean", "mean"),
                switch_rate_mean=("switch_rate_mean", "mean"),
                eco_collapsed_frac=("eco_collapsed", "mean"),
            )
        )
        df_c_sum.to_csv(OUT_DIR / "diffusion_collapse_threshold.csv", index=False)
        print(f"[Exp 3B] Completed in {time.perf_counter() - t2:.1f}s.", flush=True)

    # 3) Large-lattice L=100 check for spatial scale xi(D)
    t3 = time.perf_counter()
    neigh_big = init_neighbor(l100_side * l100_side, l100_side)
    big_rec_start = ((l100_rounds * 3) // 5 // BLOCK) * BLOCK
    big_rec_rounds = l100_rounds - big_rec_start
    big_regimes = (REGIMES[0], REGIMES[1], REGIMES[3])  # active_osc_a01, active_osc_a05, weitz_osc
    big_ds = (0.0, 0.05, 0.2)
    big_rows = []
    for rname, alpha, gamma, theta, delta, r_min, r_max, rev, init_mode in big_regimes:
        specs = [
            dict(regime_name=rname, diffusion=d_val, seed=seed, side=l100_side)
            for d_val in big_ds
            for seed in l100_seeds
        ]
        n_b = len(specs)
        print(f"[Exp 3C:{rname} L={l100_side}] Running {n_b} large-lattice runs...", flush=True)
        inits = [
            initialize_regime_state(
                neigh_big, int(sp["seed"]), mode=init_mode,
                r_min=r_min, r_max=r_max, gamma=gamma,
                epsilon=EPSILON, cost=COST, reverse_feedback=rev,
            )
            for sp in specs
        ]
        tr_b, cnt_b, env_b, occ_b = record_eco_fields_batch(
            np.stack([x[0] for x in inits]),
            np.stack([x[1] for x in inits]),
            np.stack([x[2] for x in inits]),
            np.stack([x[3] for x in inits]),
            neigh_big,
            np.full(n_b, alpha, dtype=np.float64),
            np.full(n_b, gamma, dtype=np.float64),
            np.full(n_b, EPSILON, dtype=np.float64),
            np.full(n_b, theta, dtype=np.float64),
            np.full(n_b, delta, dtype=np.float64),
            np.array([sp["diffusion"] for sp in specs], dtype=np.float64),
            np.full(n_b, r_min, dtype=np.float64),
            np.full(n_b, r_max, dtype=np.float64),
            np.full(n_b, rev, dtype=np.bool_),
            np.zeros(n_b, dtype=np.bool_),
            np.array([int(sp["seed"]) + 480_000 for sp in specs], dtype=np.int64),
            l100_rounds, big_rec_start, BLOCK, COST,
        )
        for k, sp in enumerate(specs):
            diag = analyze_spatial_run(tr_b[k], cnt_b[k], env_b[k], occ_b[k], l100_side, big_rec_rounds, BLOCK)
            big_rows.append({**sp, **diag})
        del tr_b, cnt_b, env_b, occ_b
    df_big = pd.DataFrame(big_rows)
    df_big.to_csv(OUT_DIR / "diffusion_L100_per_seed.csv", index=False)
    df_big_sum = (
        df_big.groupby(["regime_name", "side", "diffusion"], as_index=False)[
            [
                "cooperation_mean", "cooperation_span", "environment_mean", "env_span",
                "coherence_median", "defect_density_per_10k", "wave_speed_sites_per_round",
                "xi_1e", "xi_conn_1e", "sync_ratio", "env_xi_1e", "env_xi_conn_1e", "env_sync_ratio",
            ]
        ]
        .mean()
    )
    df_big_sum.to_csv(OUT_DIR / "diffusion_L100_summary.csv", index=False)
    print(f"[Exp 3C] Finished in {time.perf_counter() - t3:.1f}s. Total: {time.perf_counter() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
