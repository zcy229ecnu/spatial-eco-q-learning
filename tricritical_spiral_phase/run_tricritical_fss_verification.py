"""Exp 2: Rigorous Tricriticality Verification — Ramp-Rate Convergence, Finite-Size Scaling (L=30..100), & Bimodality.

Three independent statistical-physics tests for the candidate tricritical / critical end point delta_TCP:
  1. Ramp-rate convergence test: step_rounds in {150k, 300k, 600k} on (alpha=0.1, gamma=0.9) across
     delta in {0.05, 0.12, 0.20, 0.25, 0.30, 0.38, 0.60} to separate true equilibrium bistability from
     dynamical ramp-lag artifacts!
  2. Finite-Size Scaling (L in {30, 50, 75, 100}) across first-order (delta < delta_TCP), near-tricritical
     (delta ~ delta_TCP), and continuous (delta > delta_TCP) regimes for BOTH (alpha=0.1, gamma=0.9) and
     (alpha=0.5, gamma=0.996): extracts L-scaling of hyst_width, max_jump, chi_max(L), and Binder U_4(L).
  3. Long-run (1.8M rounds) fixed-(r_max, delta) block-cooperation histograms P(f_C) proving bimodal
     double-peak phase coexistence below delta_TCP merging into broad critical unimodal peak at delta_TCP.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SRC_DIR = ROOT / "src"
for p in (str(HERE), str(SRC_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from run_phase_diagram_2d import run_plane, summarize_phase_2d  # noqa: E402
from spatial_eco_pgg.engine import (  # noqa: E402
    BLOCK,
    COST,
    EPSILON,
    R_MIN,
    SIDE,
    THETA,
    advance_eco_blocks_batch,
    init_neighbor,
    initialize_regime_state,
)
from spatial_eco_pgg.metrics import late_start  # noqa: E402

OUT_DIR = HERE / "results"


def run_bimodal_histograms(smoke: bool = False) -> pd.DataFrame:
    """Long fixed-(r_max, delta) trajectories recording cooperation distributions P(f_C)."""
    side = 16 if smoke else SIDE
    n_agents = side * side
    neighbors = init_neighbor(n_agents, side)
    rounds = 36_000 if smoke else 1_800_000
    seeds = [2026] if smoke else [2026, 2027, 2028, 2029]

    # Targeted points dead-center on the transition line r_mid(delta) from scout ramps
    targets = [
        ("a01_g09", 0.1, 0.9, 0.05, 5.14),
        ("a01_g09", 0.1, 0.9, 0.12, 5.07),
        ("a01_g09", 0.1, 0.9, 0.22, 5.025),
        ("a01_g09", 0.1, 0.9, 0.28, 4.99),
        ("a01_g09", 0.1, 0.9, 0.35, 4.95),
        ("a01_g09", 0.1, 0.9, 0.60, 4.85),
        ("a01_g09", 0.1, 0.9, 1.00, 4.75),
        ("a05_g996", 0.5, 0.996, 0.01, 4.58),
        ("a05_g996", 0.5, 0.996, 0.03, 4.66),
        ("a05_g996", 0.5, 0.996, 0.06, 4.70),
        ("a05_g996", 0.5, 0.996, 0.20, 4.62),
    ]
    if smoke:
        targets = targets[:2]

    specs = []
    q_l, a_l, s_l, e_l = [], [], [], []
    for plane, alpha, gamma, d, rmx in targets:
        for mode in ("random", "high", "stripe"):
            for s in seeds:
                q, a, st, env = initialize_regime_state(
                    neighbors, s, mode=mode, r_min=R_MIN, r_max=rmx, gamma=gamma,
                )
                specs.append((plane, alpha, gamma, d, rmx, mode, s))
                q_l.append(q); a_l.append(a); s_l.append(st); e_l.append(env)

    n = len(specs)
    alphas = np.array([x[1] for x in specs], dtype=np.float64)
    gammas = np.array([x[2] for x in specs], dtype=np.float64)
    deltas = np.array([x[3] for x in specs], dtype=np.float64)
    rmaxs = np.array([x[4] for x in specs], dtype=np.float64)
    seed_arr = np.array([x[6] for x in specs], dtype=np.int64)
    tail = late_start(rounds, BLOCK)

    print(f"[Bimodal Histograms] running {n} trajectories x {rounds:,} rounds (L={side})...", flush=True)
    traces, _ = advance_eco_blocks_batch(
        np.stack(q_l), np.stack(a_l), np.stack(s_l), np.stack(e_l),
        neighbors, alphas, gammas,
        np.full(n, EPSILON, dtype=np.float64),
        np.full(n, THETA, dtype=np.float64),
        deltas,
        np.zeros(n, dtype=np.float64),
        np.full(n, R_MIN, dtype=np.float64),
        rmaxs,
        np.zeros(n, dtype=np.bool_),
        np.zeros(n, dtype=np.bool_),
        seed_arr, rounds, BLOCK, COST, tail,
    )

    bins = np.linspace(0.0, 1.0, 51)
    rows = []
    for i, (plane, alpha, gamma, d, rmx, mode, s) in enumerate(specs):
        fc = traces[i, tail // BLOCK :, 0]
        hist, _ = np.histogram(fc, bins=bins, density=True)
        mu = float(np.mean(fc))
        diff = fc - mu
        m2 = float(np.mean(diff ** 2))
        m3 = float(np.mean(diff ** 3))
        m4 = float(np.mean(diff ** 4))
        u4 = float(1.0 - m4 / (3.0 * m2 * m2)) if m2 > 1e-14 else 0.0
        skew = m3 / (m2 ** 1.5) if m2 > 1e-14 else 0.0
        kurt = m4 / (m2 ** 2) if m2 > 1e-14 else 3.0
        # Sarle's bimodality coefficient BC = (skew^2 + 1) / kurt (> 5/9 = 0.556 signals bimodality)
        bc = float((skew * skew + 1.0) / max(1e-9, kurt))
        row = {
            "plane": plane, "alpha": alpha, "gamma": gamma, "delta": d, "r_max": rmx,
            "init_mode": mode, "seed": s, "fc_mean": mu, "fc_sd": float(np.sqrt(m2)),
            "chi_t": float(n_agents * m2), "binder_u4": u4, "sarle_bc": bc,
            "frac_low_lt045": float(np.mean(fc < 0.45)),
            "frac_high_gt065": float(np.mean(fc > 0.65)),
        }
        for b_idx in range(50):
            row[f"h{b_idx:02d}"] = float(hist[b_idx])
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    # Part 1: Ramp-rate convergence check on (alpha=0.1, gamma=0.9)
    ramp_frames = []
    if args.smoke:
        r_conv = np.array([4.6, 5.0, 5.4], dtype=np.float64)
        d_conv = np.array([0.05, 0.35], dtype=np.float64)
        for sr in (4_000, 8_000):
            df_r = run_plane(f"a01_g09_step{sr}", 0.1, 0.9, d_conv, r_conv, [2026], side=16, step_rounds=sr, burn_rounds=2_000)
            df_r["step_rounds"] = sr
            ramp_frames.append(df_r)
    else:
        r_conv = np.array([
            4.5, 4.7, 4.8, 4.85, 4.9, 4.95, 4.975, 5.0, 5.025, 5.05, 5.075, 5.1, 5.15, 5.2, 5.3, 5.45, 5.65,
        ], dtype=np.float64)
        d_conv = np.array([0.05, 0.12, 0.20, 0.25, 0.30, 0.38, 0.60], dtype=np.float64)
        for sr in (150_000, 300_000, 600_000):
            df_r = run_plane(
                f"a01_g09_step{sr}", 0.1, 0.9, d_conv, r_conv,
                seeds=[2026, 2027, 2028], side=SIDE, step_rounds=sr, burn_rounds=min(150_000, sr),
            )
            df_r["step_rounds"] = sr
            ramp_frames.append(df_r)

    df_ramp = pd.concat(ramp_frames, ignore_index=True)
    _, bound_ramp = summarize_phase_2d(df_ramp)

    # Part 2: Finite-Size Scaling across L in {30, 50, 75, 100}
    fss_frames = []
    if args.smoke:
        for L in (16, 24):
            df_f = run_plane(f"fss_a01_g09_L{L}", 0.1, 0.9, np.array([0.05, 0.35]), np.array([4.6, 5.0, 5.4]), [2026], side=L, step_rounds=4_000, burn_rounds=2_000)
            fss_frames.append(df_f)
    else:
        d_fss_g09 = np.array([0.05, 0.16, 0.24, 0.30, 0.60], dtype=np.float64)
        r_fss_g09 = np.array([
            4.5, 4.7, 4.8, 4.85, 4.9, 4.95, 4.975, 5.0, 5.025, 5.05, 5.075, 5.1, 5.15, 5.25, 5.4, 5.6,
        ], dtype=np.float64)
        d_fss_g996 = np.array([0.01, 0.035, 0.10], dtype=np.float64)
        r_fss_g996 = np.array([
            4.0, 4.25, 4.4, 4.5, 4.55, 4.6, 4.65, 4.7, 4.75, 4.8, 4.9, 5.1, 5.4,
        ], dtype=np.float64)
        for L, n_s in ((30, 4), (50, 4), (75, 3), (100, 3)):
            s_list = list(range(2026, 2026 + n_s))
            sr_g09 = 180_000 if L <= 50 else 140_000
            sr_g996 = 140_000 if L <= 50 else 120_000
            fss_frames.append(run_plane(f"fss_a01_g09_L{L}", 0.1, 0.9, d_fss_g09, r_fss_g09, s_list, side=L, step_rounds=sr_g09, burn_rounds=80_000))
            fss_frames.append(run_plane(f"fss_a05_g996_L{L}", 0.5, 0.996, d_fss_g996, r_fss_g996, s_list, side=L, step_rounds=sr_g996, burn_rounds=60_000))

    df_fss = pd.concat(fss_frames, ignore_index=True)
    grid_fss, bound_fss = summarize_phase_2d(df_fss)

    # Part 3: Long-run bimodal distributions P(f_C)
    df_hist = run_bimodal_histograms(smoke=args.smoke)

    suffix = "_smoke" if args.smoke else ""
    bound_ramp.to_csv(OUT_DIR / f"tricritical_ramprate_boundaries{suffix}.csv", index=False)
    grid_fss.to_csv(OUT_DIR / f"tricritical_fss_grid{suffix}.csv", index=False)
    bound_fss.to_csv(OUT_DIR / f"tricritical_fss_boundaries{suffix}.csv", index=False)
    df_hist.to_csv(OUT_DIR / f"tricritical_bimodal_histograms{suffix}.csv", index=False)

    print("\n=== RAMP-RATE CONVERGENCE ===", flush=True)
    print(bound_ramp[["plane", "delta", "hyst_width", "max_hyst_gap", "hyst_area", "max_jump"]].to_string(index=False), flush=True)
    print("\n=== FSS BOUNDARIES ===", flush=True)
    print(bound_fss[["plane", "side", "delta", "hyst_width", "max_hyst_gap", "hyst_area", "max_jump", "chi_t_peak", "binder_u4_min"]].to_string(index=False), flush=True)
    print(f"Exp 2 DONE in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
