"""Exp B: Non-learning payoff & exploration parameters (r_max, epsilon, r_min, c) on oscillations & 2D spiral waves.

Runs BOTH:
  - Part B1 (L=50, 8 seeds): macroscopic oscillation amplitude/period AND spiral vs sync attractor fraction
    at (alpha=0.1, gamma=0.996) and (alpha=0.5, gamma=0.996).
  - Part B2 (L=100, 4 seeds, alpha=0.5, gamma=0.996): clean spiral-gas regime eliminating finite-size
    annihilation to measure continuous curves of vortex defect density rho_defect, Kuramoto R,
    wavefront speed v, spiral wavelength lambda, local period T_local, and correlation length xi.
Also saves representative 2D cooperation/environment/phase/vortex snapshots for publication figures.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from common import (  # noqa: E402
    BASELINE,
    analyze_spatial_run,
    initialize_custom_state,
    record_eco_fields_batch_full,
)
from spatial_eco_pgg.engine import BLOCK, init_neighbor  # noqa: E402

OUT_DIR = HERE / "results"


def run_spatial_spec_group(
    specs: list[dict[str, Any]],
    side: int,
    total_rounds: int,
    record_start: int,
    chunk_size: int = 24,
    snapshot_keys: set[tuple[str, str, str, int]] | None = None,
    block: int = BLOCK,
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    """Run homogeneous (side, total_rounds, record_start) spatial specs in memory-safe chunks."""
    n_agents = side * side
    neighbors = init_neighbor(n_agents, side)
    rows: list[dict[str, Any]] = []
    snaps: dict[str, np.ndarray] = {}
    snapshot_keys = snapshot_keys or set()

    for start in range(0, len(specs), chunk_size):
        chunk = specs[start : start + chunk_size]
        m = len(chunk)
        q = np.empty((m, n_agents, 3, 2), dtype=np.float64)
        actions = np.empty((m, n_agents), dtype=np.int32)
        states = np.empty((m, n_agents), dtype=np.int32)
        env = np.empty((m, n_agents), dtype=np.float64)
        alphas = np.empty(m, dtype=np.float64)
        gammas = np.empty(m, dtype=np.float64)
        epsilons = np.empty(m, dtype=np.float64)
        thetas = np.empty(m, dtype=np.float64)
        deltas = np.empty(m, dtype=np.float64)
        diffusions = np.empty(m, dtype=np.float64)
        r_mins = np.empty(m, dtype=np.float64)
        r_maxs = np.empty(m, dtype=np.float64)
        costs = np.empty(m, dtype=np.float64)
        seeds = np.empty(m, dtype=np.int64)

        for i, sp in enumerate(chunk):
            qi, ai, si, ei = initialize_custom_state(
                n_agents=n_agents,
                seed=int(sp["seed"]),
                fc0=float(sp.get("fc0", BASELINE["fc0"])),
                env_init=sp.get("env_init", BASELINE["env_init"]),
                q_init_std=float(sp.get("q_init_std", BASELINE["q_init_std"])),
            )
            q[i] = qi
            actions[i] = ai
            states[i] = si
            env[i] = ei
            alphas[i] = float(sp["alpha"])
            gammas[i] = float(sp["gamma"])
            epsilons[i] = float(sp["epsilon"])
            thetas[i] = float(sp["theta"])
            deltas[i] = float(sp["delta"])
            diffusions[i] = float(sp["diffusion"])
            r_mins[i] = float(sp["r_min"])
            r_maxs[i] = float(sp["r_max"])
            costs[i] = float(sp["cost"])
            seeds[i] = int(sp["seed"])

        traces, counts, env_fields, greedy_occ = record_eco_fields_batch_full(
            q, actions, states, env, neighbors,
            alphas, gammas, epsilons, thetas, deltas, diffusions,
            r_mins, r_maxs, costs, seeds,
            total_rounds, record_start, block,
        )

        n_workers = max(1, min(m, int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 8))))

        def _post(idx_local: int) -> tuple[int, dict[str, Any], dict[str, np.ndarray] | None]:
            sp_i = chunk[idx_local]
            skey = (sp_i["param_name"], sp_i["context"], sp_i["param_value_str"], int(sp_i["seed"]))
            want_snap = skey in snapshot_keys
            d_i, sn_i = analyze_spatial_run(
                traces[idx_local], counts[idx_local], env_fields[idx_local], greedy_occ[idx_local],
                side=side, total_rounds=total_rounds, record_start=record_start,
                block=block, capture_snapshot=want_snap,
            )
            return idx_local, d_i, sn_i

        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            results_chunk = list(pool.map(_post, range(m)))

        for i, diag, snap in results_chunk:
            sp = chunk[i]
            rows.append({**sp, "side": side, "record_start": record_start, **diag})
            if snap is not None:
                prefix = f"L{side}__{sp['param_name']}__{sp['context']}__{sp['param_value_str']}__s{sp['seed']}"
                for k, arr in snap.items():
                    snaps[f"{prefix}__{k}"] = arr

        print(
            f"  [L={side} total={total_rounds:,}] finished {min(start + chunk_size, len(specs))}/{len(specs)}",
            flush=True,
        )
    return rows, snaps


def make_spec(param_name: str, context: str, val: float | str, seed: int, **overrides: Any) -> dict[str, Any]:
    return {
        "param_name": param_name,
        "context": context,
        "param_value_str": str(val),
        "param_value_num": float(val) if isinstance(val, (int, float)) else np.nan,
        "seed": int(seed),
        **BASELINE,
        **overrides,
    }


def summarize_spatial(df: pd.DataFrame) -> pd.DataFrame:
    grp_cols = ["side", "param_name", "context", "param_value_str", "param_value_num"]
    rows: list[dict[str, Any]] = []
    for keys, g in df.groupby(grp_cols, dropna=False, sort=False):
        side, p_name, ctx, p_str, p_num = keys
        osc_g = g[g["local_osc_active"]]
        rows.append({
            "side": int(side),
            "param_name": p_name,
            "context": ctx,
            "param_value_str": p_str,
            "param_value_num": p_num,
            "n_seeds": int(len(g)),
            "stationary_frac": float(g["window_check"].mean()),
            "fc_mean": float(g["cooperation_mean"].mean()),
            "fc_span_mean": float(g["cooperation_span"].mean()),
            "fc_span_sd": float(g["cooperation_span"].std(ddof=0)),
            "env_mean": float(g["environment_mean"].mean()),
            "env_span_mean": float(g["env_span"].mean()),
            "p_s0_mean": float(g["p_s0_mean"].mean()),
            "p_s1_mean": float(g["p_s1_mean"].mean()),
            "p_s2_mean": float(g["p_s2_mean"].mean()),
            "switch_rate_mean": float(g["switch_rate_mean"].mean()),
            "drops_per_100k_mean": float(g["drops_per_100k"].mean()),
            "near_periodic_frac": float(g["near_periodic"].mean()),
            "period_gap_median": float(g["median_gap_rounds"].median()),
            "t_local_median": float(osc_g["t_local_rounds"].median()) if len(osc_g) else np.nan,
            "t_global_median": float(osc_g["t_global_rounds"].median()) if len(osc_g) else np.nan,
            "local_osc_frac": float(g["local_osc_active"].mean()),
            "eco_collapse_frac": float(g["eco_collapsed"].mean()),
            "global_sync_frac": float(g["is_global_sync"].mean()),
            "planar_wave_frac": float(g["is_planar_wave"].mean()),
            "spiral_wave_frac": float(g["is_spiral_wave"].mean()),
            "coherence_median": float(osc_g["coherence_median"].median()) if len(osc_g) else np.nan,
            "coherence_mean": float(osc_g["coherence_mean"].mean()) if len(osc_g) else np.nan,
            "defect_density_mean": float(osc_g["defect_density_per_10k"].mean()) if len(osc_g) else 0.0,
            "defect_density_median": float(osc_g["defect_density_per_10k"].median()) if len(osc_g) else 0.0,
            "qualified_windings_mean": float(osc_g["qualified_windings_mean"].mean()) if len(osc_g) else 0.0,
            "frames_with_winding_mean": float(osc_g["frames_with_winding_frac"].mean()) if len(osc_g) else 0.0,
            "wave_speed_median": float(osc_g["wave_speed_sites_per_round"].replace(np.inf, np.nan).median()) if len(osc_g) else np.nan,
            "wavelength_phase_median": float(osc_g["wavelength_phase_sites"].median()) if len(osc_g) else np.nan,
            "wavelength_sf_median": float(osc_g["wavelength_sites"].median()) if len(osc_g) else np.nan,
            "xi_1e_mean": float(g["xi_1e"].mean()),
            "xi_conn_1e_mean": float(g["xi_conn_1e"].mean()),
            "env_xi_conn_1e_mean": float(g["env_xi_conn_1e"].mean()),
            "sigma_local_mean": float(g["sigma_local"].mean()),
            "sync_ratio_mean": float(g["sync_ratio"].mean()),
        })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    all_rows: list[dict[str, Any]] = []
    all_snaps: dict[str, np.ndarray] = {}

    if args.smoke:
        s50 = [2026, 2027]
        s100 = [2026]
        specs_a05 = [
            make_spec("r_max", "a05_g996", v, s, alpha=0.5, gamma=0.996, r_max=v)
            for v in (5.4, 8.0) for s in s50
        ] + [
            make_spec("epsilon", "a05_g996", v, s, alpha=0.5, gamma=0.996, epsilon=v)
            for v in (0.01, 0.05) for s in s50
        ]
        r1, sn1 = run_spatial_spec_group(
            specs_a05, side=20, total_rounds=24_000, record_start=12_000, chunk_size=8,
            snapshot_keys={("r_max", "a05_g996", "5.4", 2026), ("r_max", "a05_g996", "8.0", 2026)},
        )
        all_rows.extend(r1)
        all_snaps.update(sn1)

        specs_l100 = [
            make_spec("r_max", "a05_g996_L100", v, s, alpha=0.5, gamma=0.996, r_max=v)
            for v in (6.0, 8.0) for s in s100
        ]
        r2, sn2 = run_spatial_spec_group(
            specs_l100, side=24, total_rounds=24_000, record_start=12_000, chunk_size=4,
            snapshot_keys={("r_max", "a05_g996_L100", "6.0", 2026)},
        )
        all_rows.extend(r2)
        all_snaps.update(sn2)
    else:
        seeds_50 = list(range(2026, 2034))   # 8 seeds
        seeds_100 = list(range(2026, 2030))  # 4 seeds

        rmax_grid = [5.1, 5.2, 5.4, 5.6, 6.0, 6.5, 7.0, 7.5, 8.0, 9.0, 10.0, 12.0, 15.0]
        eps_grid = [0.002, 0.004, 0.006, 0.01, 0.015, 0.02, 0.03, 0.05, 0.08, 0.12, 0.20]
        rmin_grid = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        cost_grid = [0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0]

        # Group 1: L=50 at (alpha=0.1, gamma=0.996), total=900k, record last 300k
        specs_a01: list[dict[str, Any]] = []
        for v in rmax_grid:
            for s in seeds_50:
                specs_a01.append(make_spec("r_max", "a01_g996", v, s, alpha=0.1, gamma=0.996, r_max=v))
        for v in eps_grid:
            for s in seeds_50:
                specs_a01.append(make_spec("epsilon", "a01_g996", v, s, alpha=0.1, gamma=0.996, epsilon=v))

        print(f"Exp B Group 1 (L=50, a=0.1, g=0.996): {len(specs_a01)} runs...", flush=True)
        r1, sn1 = run_spatial_spec_group(
            specs_a01, side=50, total_rounds=900_000, record_start=600_000, chunk_size=24,
            snapshot_keys={
                ("r_max", "a01_g996", "5.2", 2026),
                ("r_max", "a01_g996", "6.0", 2026),
                ("r_max", "a01_g996", "8.0", 2026),
                ("r_max", "a01_g996", "12.0", 2026),
                ("epsilon", "a01_g996", "0.004", 2026),
                ("epsilon", "a01_g996", "0.03", 2026),
            },
        )
        all_rows.extend(r1)
        all_snaps.update(sn1)

        # Group 2: L=50 at (alpha=0.5, gamma=0.996), total=600k, record last 180k
        specs_a05: list[dict[str, Any]] = []
        for v in rmax_grid:
            for s in seeds_50:
                specs_a05.append(make_spec("r_max", "a05_g996", v, s, alpha=0.5, gamma=0.996, r_max=v))
        for v in eps_grid:
            for s in seeds_50:
                specs_a05.append(make_spec("epsilon", "a05_g996", v, s, alpha=0.5, gamma=0.996, epsilon=v))
        for v in rmin_grid:
            for s in seeds_50:
                specs_a05.append(make_spec("r_min", "a05_g996_th1", v, s, alpha=0.5, gamma=0.996, theta=1.0, r_min=v))
                specs_a05.append(make_spec("r_min", "a05_g996_th055", v, s, alpha=0.5, gamma=0.996, theta=0.55, r_min=v))
        for v in cost_grid:
            for s in seeds_50:
                specs_a05.append(make_spec("cost", "a05_g996_fixedQ", v, s, alpha=0.5, gamma=0.996, cost=v, q_init_std=1.0))
                specs_a05.append(make_spec("cost", "a05_g996_scaledQ", v, s, alpha=0.5, gamma=0.996, cost=v, q_init_std=v))

        print(f"Exp B Group 2 (L=50, a=0.5, g=0.996): {len(specs_a05)} runs...", flush=True)
        r2, sn2 = run_spatial_spec_group(
            specs_a05, side=50, total_rounds=600_000, record_start=420_000, chunk_size=24,
            snapshot_keys={
                ("r_max", "a05_g996", "5.2", 2026),
                ("r_max", "a05_g996", "6.0", 2026),
                ("r_max", "a05_g996", "8.0", 2026),
                ("r_max", "a05_g996", "12.0", 2026),
                ("epsilon", "a05_g996", "0.002", 2026),
                ("epsilon", "a05_g996", "0.01", 2026),
                ("epsilon", "a05_g996", "0.05", 2026),
                ("epsilon", "a05_g996", "0.12", 2026),
            },
        )
        all_rows.extend(r2)
        all_snaps.update(sn2)

        # Group 3: L=100 spiral-gas regime at (alpha=0.5, gamma=0.996), total=450k, record last 150k
        specs_l100: list[dict[str, Any]] = []
        rmax_100 = [5.2, 5.4, 5.6, 6.0, 6.5, 7.0, 7.5, 8.0, 9.0, 10.0, 12.0]
        eps_100 = [0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.20]
        cost_100 = [0.1, 0.5, 1.0, 2.0, 5.0]
        for v in rmax_100:
            for s in seeds_100:
                specs_l100.append(make_spec("r_max", "a05_g996_L100", v, s, alpha=0.5, gamma=0.996, r_max=v))
        for v in eps_100:
            for s in seeds_100:
                specs_l100.append(make_spec("epsilon", "a05_g996_L100", v, s, alpha=0.5, gamma=0.996, epsilon=v))
        for v in cost_100:
            for s in seeds_100:
                specs_l100.append(make_spec("cost", "a05_g996_L100_fixedQ", v, s, alpha=0.5, gamma=0.996, cost=v, q_init_std=1.0))

        print(f"Exp B Group 3 (L=100 spiral-gas, a=0.5, g=0.996): {len(specs_l100)} runs...", flush=True)
        r3, sn3 = run_spatial_spec_group(
            specs_l100, side=100, total_rounds=450_000, record_start=300_000, chunk_size=12,
            snapshot_keys={
                ("r_max", "a05_g996_L100", "5.4", 2026),
                ("r_max", "a05_g996_L100", "6.5", 2026),
                ("r_max", "a05_g996_L100", "8.0", 2026),
                ("r_max", "a05_g996_L100", "12.0", 2026),
                ("epsilon", "a05_g996_L100", "0.005", 2026),
                ("epsilon", "a05_g996_L100", "0.03", 2026),
                ("epsilon", "a05_g996_L100", "0.08", 2026),
            },
        )
        all_rows.extend(r3)
        all_snaps.update(sn3)

        # Group 4: Lattice size L scan across [20, 30, 40, 50, 75, 100] for unified L-dependence
        for L_val, n_s in ((20, 8), (30, 8), (40, 8), (50, 8), (75, 6), (100, 4)):
            s_list = list(range(2026, 2026 + n_s))
            sp_l = [
                make_spec("L", "a05_g996_base", L_val, s, alpha=0.5, gamma=0.996)
                for s in s_list
            ] + [
                make_spec("L", "a01_g996_base", L_val, s, alpha=0.1, gamma=0.996)
                for s in s_list
            ]
            t_tot = 600_000 if L_val <= 50 else 450_000
            r_start = 360_000 if L_val <= 50 else 270_000
            rL, snL = run_spatial_spec_group(
                sp_l, side=L_val, total_rounds=t_tot, record_start=r_start,
                chunk_size=16 if L_val <= 50 else 12,
                snapshot_keys=set(),
            )
            all_rows.extend(rL)
            all_snaps.update(snL)

    df = pd.DataFrame(all_rows)
    summary = summarize_spatial(df)

    suffix = "_smoke" if args.smoke else ""
    df.to_csv(OUT_DIR / f"spirals_payoff_eps_per_seed{suffix}.csv", index=False)
    summary.to_csv(OUT_DIR / f"spirals_payoff_eps_summary{suffix}.csv", index=False)
    if all_snaps:
        np.savez_compressed(OUT_DIR / f"spirals_payoff_eps_snapshots{suffix}.npz", **all_snaps)

    print(
        f"Exp B DONE in {time.perf_counter() - t0:.1f}s | runs={len(df)} | snaps={len(all_snaps)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
