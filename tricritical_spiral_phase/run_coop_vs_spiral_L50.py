"""Exp 3: Joint Cooperation vs Spatial-Order / Spiral-Wave Phase Boundaries on (r_max, delta) at L=50.

Records full 2D spatiotemporal cooperation & environment fields across the (r_max, delta) plane
and extracts BOTH cooperation order parameters (<f_C>, <n>, p_S2) AND spatial/spiral order parameters
(Kuramoto R, topological vortex density rho_defect, coherent spectral concentration, local oscillation
amplitude sigma_local, wave speed v, wavelength lambda, correlation lengths xi_C & xi_n) across:
  1. (alpha=0.5, gamma=0.996): 10 deltas x 18 r_max (primary dual tricritical + spiral-wave plane)
  2. (alpha=0.1, gamma=0.996): 6 deltas x 14 r_max  (slow oscillatory cross-check)
  3. (alpha=0.1, gamma=0.9):   6 deltas x 13 r_max  (testing critical opalescence xi_C peak at delta_TCP!)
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
ROOT = HERE.parent
for p in (str(ROOT / "src"), str(ROOT / "param_sweep_nonlearning")):
    if p not in sys.path:
        sys.path.insert(0, p)

from common import (  # noqa: E402
    BASELINE,
    analyze_spatial_run,
    initialize_custom_state,
    record_eco_fields_batch_full,
)
from spatial_eco_pgg.engine import BLOCK, init_neighbor  # noqa: E402

OUT_DIR = HERE / "results"


def run_2d_spatial_grid(
    specs: list[dict[str, Any]],
    side: int,
    total_rounds: int,
    record_start: int,
    chunk_size: int = 32,
    snapshot_keys: set[tuple[str, float, float, int]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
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
            qi, ai, si, ei = initialize_custom_state(n_agents, sp["seed"], fc0=0.5, env_init="uniform", q_init_std=1.0)
            q[i] = qi; actions[i] = ai; states[i] = si; env[i] = ei
            alphas[i] = sp["alpha"]; gammas[i] = sp["gamma"]; epsilons[i] = sp["epsilon"]
            thetas[i] = sp["theta"]; deltas[i] = sp["delta"]; diffusions[i] = sp["diffusion"]
            r_mins[i] = sp["r_min"]; r_maxs[i] = sp["r_max"]; costs[i] = sp["cost"]
            seeds[i] = sp["seed"]

        traces, counts, env_fields, greedy_occ = record_eco_fields_batch_full(
            q, actions, states, env, neighbors,
            alphas, gammas, epsilons, thetas, deltas, diffusions,
            r_mins, r_maxs, costs, seeds,
            total_rounds, record_start, BLOCK,
        )

        n_workers = max(1, min(m, int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 8))))

        def _post(idx_l: int) -> tuple[int, dict[str, Any], dict[str, np.ndarray] | None]:
            sp_i = chunk[idx_l]
            skey = (sp_i["plane"], float(sp_i["delta"]), float(sp_i["r_max"]), int(sp_i["seed"]))
            want = skey in snapshot_keys
            d_i, sn_i = analyze_spatial_run(
                traces[idx_l], counts[idx_l], env_fields[idx_l], greedy_occ[idx_l],
                side=side, total_rounds=total_rounds, record_start=record_start,
                block=BLOCK, capture_snapshot=want,
            )
            return idx_l, d_i, sn_i

        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            res = list(pool.map(_post, range(m)))

        for i, diag, snap in res:
            sp = chunk[i]
            # Distinguish coherent spiral waves (high local spectral concentration >= 0.25) from incoherent flickering!
            loc_conc = float(diag.get("local_spectral_conc", 0.0))
            sig_loc = float(diag.get("sigma_local", 0.0))
            v_med = float(diag.get("qualified_windings_median", 0.0))
            v_frac = float(diag.get("frames_with_winding_frac", 0.0))
            coherent_osc = bool(sig_loc >= 0.06 and loc_conc >= 0.25)
            coherent_spiral = bool(
                coherent_osc
                and np.isfinite(v_frac) and v_frac >= 0.50
                and np.isfinite(v_med) and v_med >= 1.0
                and not bool(diag.get("is_global_sync", False))
            )
            rows.append({
                **sp,
                "side": side,
                "coherent_osc": coherent_osc,
                "coherent_spiral": coherent_spiral,
                **diag,
            })
            if snap is not None:
                pref = f"L{side}__{sp['plane']}__d{sp['delta']}__r{sp['r_max']}__s{sp['seed']}"
                for k, arr in snap.items():
                    snaps[f"{pref}__{k}"] = arr

        print(f"  [L={side} {chunk[0]['plane']}] {min(start + chunk_size, len(specs))}/{len(specs)}", flush=True)
    return rows, snaps


def summarize_spatial_2d(df: pd.DataFrame) -> pd.DataFrame:
    grp = ["plane", "side", "alpha", "gamma", "delta", "r_max"]
    rows = []
    for keys, g in df.groupby(grp, sort=True):
        plane, side, alpha, gamma, delta, rmx = keys
        coh = g[g["coherent_osc"]]
        rows.append({
            "plane": plane, "side": int(side), "alpha": float(alpha), "gamma": float(gamma),
            "delta": float(delta), "r_max": float(rmx), "n_seeds": int(len(g)),
            "stationary_frac": float(g["window_check"].mean()),
            "fc_mean": float(g["cooperation_mean"].mean()),
            "fc_span_mean": float(g["cooperation_span"].mean()),
            "env_mean": float(g["environment_mean"].mean()),
            "env_span_mean": float(g["env_span"].mean()),
            "p_s0_mean": float(g["p_s0_mean"].mean()),
            "p_s1_mean": float(g["p_s1_mean"].mean()),
            "p_s2_mean": float(g["p_s2_mean"].mean()),
            "switch_rate_mean": float(g["switch_rate_mean"].mean()),
            "sigma_local_mean": float(g["sigma_local"].mean()),
            "sync_ratio_mean": float(g["sync_ratio"].mean()),
            "local_spectral_conc_mean": float(g["local_spectral_conc"].mean()),
            "coherent_osc_frac": float(g["coherent_osc"].mean()),
            "coherent_spiral_frac": float(g["coherent_spiral"].mean()),
            "global_sync_frac": float(g["is_global_sync"].mean()),
            "planar_wave_frac": float(g["is_planar_wave"].mean()),
            "spiral_wave_frac": float(g["is_spiral_wave"].mean()),
            "coherence_R_mean": float(coh["coherence_mean"].mean()) if len(coh) else np.nan,
            "coherence_R_all": float(g["coherence_mean"].mean()),
            "defect_density_coh": float(coh["defect_density_per_10k"].mean()) if len(coh) else 0.0,
            "defect_density_all": float(g["defect_density_per_10k"].fillna(0.0).mean()),
            "t_local_median": float(coh["t_local_rounds"].median()) if len(coh) else np.nan,
            "wave_speed_median": float(coh["wave_speed_sites_per_round"].replace(np.inf, np.nan).median()) if len(coh) else np.nan,
            "wavelength_phase_median": float(coh["wavelength_phase_sites"].median()) if len(coh) else np.nan,
            "xi_1e_mean": float(g["xi_1e"].mean()),
            "xi_conn_1e_mean": float(g["xi_conn_1e"].mean()),
            "env_xi_conn_1e_mean": float(g["env_xi_conn_1e"].mean()),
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

    def mk(plane: str, alpha: float, gamma: float, d: float, rmx: float, s: int) -> dict[str, Any]:
        return {**BASELINE, "plane": plane, "alpha": alpha, "gamma": gamma, "delta": d, "r_max": rmx, "seed": s}

    if args.smoke:
        specs = [mk("a05_g996", 0.5, 0.996, d, r, 2026) for d in (0.02, 0.2) for r in (4.5, 5.2, 8.0)]
        r1, sn1 = run_2d_spatial_grid(specs, side=20, total_rounds=24_000, record_start=12_000, chunk_size=8,
                                      snapshot_keys={("a05_g996", 0.02, 5.2, 2026)})
        all_rows.extend(r1); all_snaps.update(sn1)
    else:
        seeds = [2026, 2027, 2028, 2029]

        # 1. Primary spiral + tricritical plane: (alpha=0.5, gamma=0.996), L=50
        d_a05 = [0.005, 0.015, 0.03, 0.05, 0.10, 0.20, 0.35, 0.50, 0.75, 1.0]
        r_a05 = [3.6, 4.0, 4.3, 4.5, 4.65, 4.75, 4.85, 4.95, 5.05, 5.15, 5.3, 5.6, 6.0, 7.0, 8.0, 10.0, 12.0, 15.0]
        sp1 = [mk("a05_g996", 0.5, 0.996, d, r, s) for d in d_a05 for r in r_a05 for s in seeds]
        r1, sn1 = run_2d_spatial_grid(sp1, side=50, total_rounds=450_000, record_start=300_000, chunk_size=32)
        all_rows.extend(r1); all_snaps.update(sn1)

        # 2. Slow oscillatory plane: (alpha=0.1, gamma=0.996), L=50
        d_a01 = [0.005, 0.02, 0.05, 0.10, 0.35, 1.0]
        r_a01 = [3.6, 4.0, 4.4, 4.6, 4.8, 5.0, 5.2, 5.5, 6.0, 7.0, 8.0, 10.0, 12.0, 15.0]
        sp2 = [mk("a01_g996", 0.1, 0.996, d, r, s) for d in d_a01 for r in r_a01 for s in seeds]
        r2, sn2 = run_2d_spatial_grid(sp2, side=50, total_rounds=600_000, record_start=400_000, chunk_size=32)
        all_rows.extend(r2); all_snaps.update(sn2)

        # 3. Tricritical plane spatial correlation check: (alpha=0.1, gamma=0.9), L=50
        d_g09 = [0.02, 0.10, 0.22, 0.30, 0.50, 1.0]
        r_g09 = [4.4, 4.6, 4.75, 4.85, 4.95, 5.0, 5.05, 5.1, 5.15, 5.25, 5.4, 6.0, 8.0]
        sp3 = [mk("a01_g09", 0.1, 0.9, d, r, s) for d in d_g09 for r in r_g09 for s in seeds]
        r3, sn3 = run_2d_spatial_grid(
            sp3, side=50, total_rounds=450_000, record_start=300_000, chunk_size=32,
            snapshot_keys={
                ("a01_g09", 0.02, 5.0, 2026),
                ("a01_g09", 0.22, 5.05, 2026),
                ("a01_g09", 0.30, 5.0, 2026),
                ("a01_g09", 1.0, 4.75, 2026),
            },
        )
        all_rows.extend(r3); all_snaps.update(sn3)

    df = pd.DataFrame(all_rows)
    summ = summarize_spatial_2d(df)
    suffix = "_smoke" if args.smoke else ""
    df.to_csv(OUT_DIR / f"coop_vs_spiral_L50_per_seed{suffix}.csv", index=False)
    summ.to_csv(OUT_DIR / f"coop_vs_spiral_L50_summary{suffix}.csv", index=False)
    if all_snaps:
        np.savez_compressed(OUT_DIR / f"coop_vs_spiral_L50_snapshots{suffix}.npz", **all_snaps)
    print(f"Exp 3 (L=50) DONE in {time.perf_counter() - t0:.1f}s | runs={len(df)}", flush=True)


if __name__ == "__main__":
    main()
