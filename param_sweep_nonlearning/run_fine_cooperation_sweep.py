"""Exp A: Ultra-fine all-parameter sweep on steady-state cooperation level.

Covers EVERY parameter of the spatial eco-evolutionary PGG Q-learning model:
  1. Payoff parameters: r_max (33 pts), r_min (16 pts), cost c (11 pts, fixed & scaled Q0)
  2. Ecological parameters: theta (23 pts), delta (19 pts), diffusion D (16 pts)
  3. Exploration & learning parameters: epsilon (20 pts), alpha (18 pts), gamma (22 pts)
  4. Initial conditions: fc0 (11 pts), env_init n0 (9 pts), Q0 std (8 pts)

Guarantees steady state via adaptive in-place continuation (900k -> 1.8M -> 3.6M -> 5.4M rounds)
until the strict 3-window stationarity check (mean_drift<=0.015, sd_drift<=0.020, env_drift<=0.015)
passes.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from common import BASELINE, run_adaptive_steady_batch  # noqa: E402
from spatial_eco_pgg.engine import BLOCK, SIDE  # noqa: E402

OUT_DIR = HERE / "results"


def build_specs(seeds: list[int], smoke: bool = False) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []

    def add(param_name: str, context: str, param_value: float | str, **overrides: Any) -> None:
        for seed in seeds:
            sp = {
                "param_name": param_name,
                "context": context,
                "param_value_str": str(param_value),
                "param_value_num": float(param_value) if isinstance(param_value, (int, float)) else np.nan,
                "seed": int(seed),
                **BASELINE,
                **overrides,
            }
            specs.append(sp)

    if smoke:
        for v in (4.5, 5.0, 8.0):
            add("r_max", "a01_g996_base", v, alpha=0.1, gamma=0.996, r_max=v)
        for v in (0.4, 1.0):
            add("theta", "a01_g996_base", v, alpha=0.1, gamma=0.996, theta=v)
        for v in (0.01, 0.1):
            add("epsilon", "a01_g996_base", v, alpha=0.1, gamma=0.996, epsilon=v)
        for v in (0.5, 2.0):
            add("cost", "a01_g996_fixedQ", v, alpha=0.1, gamma=0.996, cost=v)
        return specs

    # 1. r_max: 33 ultra-fine points dense around social-dilemma threshold r_max = 5.0
    rmax_fine = [
        2.5, 3.0, 3.5, 4.0, 4.2, 4.4, 4.5, 4.6, 4.65, 4.7, 4.75, 4.8, 4.85, 4.9, 4.95,
        5.0, 5.02, 5.05, 5.1, 5.15, 5.2, 5.3, 5.4, 5.6, 5.8, 6.0, 6.5, 7.0, 7.5, 8.0, 9.0, 10.0, 12.0,
    ]
    for ctx, a, g in (
        ("a01_g01_base", 0.1, 0.1),
        ("a01_g09_base", 0.1, 0.9),
        ("a01_g996_base", 0.1, 0.996),
    ):
        for v in rmax_fine:
            add("r_max", ctx, v, alpha=a, gamma=g, r_max=v)
    rmax_fast = [4.0, 4.5, 4.8, 4.9, 5.0, 5.05, 5.1, 5.2, 5.4, 5.6, 6.0, 6.5, 7.0, 8.0, 9.0, 10.0, 12.0]
    for v in rmax_fast:
        add("r_max", "a05_g996_base", v, alpha=0.5, gamma=0.996, r_max=v)

    # 2. r_min: 16 fine points at baseline theta=1.0 AND active-eco theta=0.55
    rmin_fine = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 3.8, 4.0, 4.2, 4.5, 4.8, 5.0, 6.0, 7.0]
    for ctx, a, g, th in (
        ("a01_g01_th1", 0.1, 0.1, 1.0),
        ("a01_g996_th1", 0.1, 0.996, 1.0),
        ("a01_g09_th055", 0.1, 0.9, 0.55),
        ("a01_g996_th055", 0.1, 0.996, 0.55),
    ):
        for v in rmin_fine:
            add("r_min", ctx, v, alpha=a, gamma=g, theta=th, r_min=v)

    # 3. theta: 23 fine points spanning x_c in [0.25, 0.91]
    theta_fine = [
        0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65,
        0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.0, 1.25, 1.5, 2.0, 3.0,
    ]
    for ctx, a, g in (
        ("a01_g01_base", 0.1, 0.1),
        ("a01_g09_base", 0.1, 0.9),
        ("a01_g996_base", 0.1, 0.996),
        ("a05_g996_base", 0.5, 0.996),
    ):
        for v in theta_fine:
            add("theta", ctx, v, alpha=a, gamma=g, theta=v)

    # 4. delta: 19 fine points at baseline theta=1.0, active theta=0.55, and dilemma r_max=4.8
    delta_fine = [
        0.0, 0.001, 0.003, 0.005, 0.01, 0.02, 0.05, 0.08, 0.1, 0.15,
        0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0,
    ]
    for ctx, a, g, th, rmx in (
        ("a01_g01_th1", 0.1, 0.1, 1.0, 8.0),
        ("a01_g996_th1", 0.1, 0.996, 1.0, 8.0),
        ("a01_g996_th055", 0.1, 0.996, 0.55, 8.0),
        ("a01_g09_rmax48", 0.1, 0.9, 1.0, 4.8),
    ):
        for v in delta_fine:
            add("delta", ctx, v, alpha=a, gamma=g, theta=th, r_max=rmx, delta=v)

    # 5. Diffusion D: 16 fine points in [0, 0.24] at baseline, active theta=0.55, and dilemma r_max=4.8
    d_fine = [
        0.0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05,
        0.075, 0.10, 0.125, 0.15, 0.18, 0.20, 0.22, 0.24,
    ]
    for ctx, a, g, th, rmx in (
        ("a01_g01_th1", 0.1, 0.1, 1.0, 8.0),
        ("a01_g996_th1", 0.1, 0.996, 1.0, 8.0),
        ("a01_g996_th055", 0.1, 0.996, 0.55, 8.0),
        ("a01_g09_rmax48", 0.1, 0.9, 1.0, 4.8),
    ):
        for v in d_fine:
            add("D", ctx, v, alpha=a, gamma=g, theta=th, r_max=rmx, diffusion=v)

    # 6. Exploration epsilon: 20 fine points across 3 orders of magnitude [0.001, 1.0]
    eps_fine = [
        0.001, 0.002, 0.003, 0.005, 0.007, 0.01, 0.015, 0.02, 0.03, 0.04,
        0.05, 0.075, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.75, 1.0,
    ]
    for ctx, a, g in (
        ("a01_g01_base", 0.1, 0.1),
        ("a01_g09_base", 0.1, 0.9),
        ("a01_g996_base", 0.1, 0.996),
        ("a05_g996_base", 0.5, 0.996),
    ):
        for v in eps_fine:
            add("epsilon", ctx, v, alpha=a, gamma=g, epsilon=v)

    # 7. Cost c: 11 fine points, both fixed Q0 ~ N(0,1) and scaled Q0 ~ N(0, c^2)
    cost_fine = [0.05, 0.1, 0.2, 0.5, 0.8, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0]
    for v in cost_fine:
        add("cost", "a01_g01_fixedQ", v, alpha=0.1, gamma=0.1, cost=v, q_init_std=1.0)
        add("cost", "a01_g996_fixedQ", v, alpha=0.1, gamma=0.996, cost=v, q_init_std=1.0)
        add("cost", "a01_g996_scaledQ", v, alpha=0.1, gamma=0.996, cost=v, q_init_std=v)

    # 8. Initial cooperation fc0: 11 fine points [0.0, 1.0]
    fc0_fine = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    for ctx, a, g, th in (
        ("a01_g01_th1", 0.1, 0.1, 1.0),
        ("a01_g996_th1", 0.1, 0.996, 1.0),
        ("a01_g996_th055", 0.1, 0.996, 0.55),
    ):
        for v in fc0_fine:
            add("fc0", ctx, v, alpha=a, gamma=g, theta=th, fc0=v)

    # 9. Initial environment n0: uniform + 8 constant levels
    n0_grid: list[float | str] = ["uniform", 0.0, 0.1, 0.25, 0.33, 0.5, 0.67, 0.85, 1.0]
    for ctx, a, g, th in (
        ("a01_g01_th1", 0.1, 0.1, 1.0),
        ("a01_g996_th1", 0.1, 0.996, 1.0),
        ("a01_g996_th055", 0.1, 0.996, 0.55),
    ):
        for v in n0_grid:
            add("n0", ctx, v, alpha=a, gamma=g, theta=th, env_init=v)

    # 10. Initial Q-table std sigma_{Q,0}: 8 points
    qstd_grid = [0.0, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0]
    for ctx, a, g in (("a01_g01_base", 0.1, 0.1), ("a01_g996_base", 0.1, 0.996)):
        for v in qstd_grid:
            add("q_init_std", ctx, v, alpha=a, gamma=g, q_init_std=v)

    # 11. Learning rate alpha: 18 fine points
    alpha_fine = [
        0.01, 0.025, 0.04, 0.06, 0.08, 0.1, 0.125, 0.15, 0.2,
        0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0,
    ]
    for ctx, g in (("g01_base", 0.1), ("g09_base", 0.9), ("g996_base", 0.996)):
        for v in alpha_fine:
            add("alpha", ctx, v, alpha=v, gamma=g)

    # 12. Discount factor gamma: 22 fine points dense near crossover & high-gamma onset
    gamma_fine = [
        0.0, 0.1, 0.3, 0.5, 0.65, 0.75, 0.8, 0.85, 0.88, 0.9, 0.92,
        0.94, 0.95, 0.96, 0.97, 0.975, 0.98, 0.985, 0.99, 0.993, 0.996, 0.999,
    ]
    for ctx, a in (("a01_base", 0.1), ("a05_base", 0.5)):
        for v in gamma_fine:
            add("gamma", ctx, v, alpha=a, gamma=v)

    return specs


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    grp_cols = ["param_name", "context", "param_value_str", "param_value_num"]
    rows: list[dict[str, Any]] = []
    for keys, g in df.groupby(grp_cols, dropna=False, sort=False):
        p_name, ctx, p_str, p_num = keys
        row = {
            "param_name": p_name,
            "context": ctx,
            "param_value_str": p_str,
            "param_value_num": p_num,
            "n_seeds": int(len(g)),
            "stationary_frac": float(g["window_check"].mean()),
            "stationary_seeds": int(g["window_check"].sum()),
            "attained_rounds_max": int(g["attained_rounds"].max()),
            "attained_rounds_mean": float(g["attained_rounds"].mean()),
            "fc_mean": float(g["cooperation_mean"].mean()),
            "fc_sd_seeds": float(g["cooperation_mean"].std(ddof=0)),
            "fc_min_seed": float(g["cooperation_mean"].min()),
            "fc_max_seed": float(g["cooperation_mean"].max()),
            "fc_span_mean": float(g["cooperation_span"].mean()),
            "fc_span_sd_seeds": float(g["cooperation_span"].std(ddof=0)),
            "env_mean": float(g["environment_mean"].mean()),
            "env_span_mean": float(g["env_span"].mean()),
            "p_s0_mean": float(g["p_s0_mean"].mean()),
            "p_s1_mean": float(g["p_s1_mean"].mean()),
            "p_s2_mean": float(g["p_s2_mean"].mean()),
            "switch_rate_mean": float(g["switch_rate_mean"].mean()),
            "drops_per_100k_mean": float(g["drops_per_100k"].mean()),
            "near_periodic_frac": float(g["near_periodic"].mean()),
            "period_median": float(g["median_gap_rounds"].median()),
            "spectral_period_median": float(g["spectral_period_rounds"].median()),
            "eco_collapsed_frac": float(g["eco_collapsed"].mean()),
            "max_fc_mean_drift": float(g["fc_mean_drift"].max()),
            "max_fc_sd_drift": float(g["fc_sd_drift"].max()),
            "max_env_mean_drift": float(g["env_mean_drift"].max()),
        }
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--side", type=int, default=SIDE)
    parser.add_argument("--seeds", type=int, nargs="+", default=[2026, 2027, 2028, 2029])
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.smoke:
        side = 16
        seeds = [2026, 2027]
        stage_totals = (18_000, 36_000)
    else:
        side = args.side
        seeds = args.seeds
        stage_totals = (900_000, 1_800_000, 3_600_000, 5_400_000)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    specs = build_specs(seeds=seeds, smoke=args.smoke)
    print(f"Exp A: running {len(specs)} trajectories (L={side}, stages={stage_totals})...", flush=True)

    rows = run_adaptive_steady_batch(specs=specs, side=side, stage_totals=stage_totals, block=BLOCK, verbose=True)
    df = pd.DataFrame(rows)
    summary = summarize(df)

    audit = (
        df.groupby(["param_name", "context"], sort=False)
        .agg(
            n_runs=("window_check", "size"),
            stationary_runs=("window_check", "sum"),
            stationary_frac=("window_check", "mean"),
            max_rounds=("attained_rounds", "max"),
            max_fc_drift=("fc_mean_drift", "max"),
            max_sd_drift=("fc_sd_drift", "max"),
            max_env_drift=("env_mean_drift", "max"),
        )
        .reset_index()
    )

    suffix = "_smoke" if args.smoke else ""
    df.to_csv(OUT_DIR / f"fine_cooperation_per_seed{suffix}.csv", index=False)
    summary.to_csv(OUT_DIR / f"fine_cooperation_summary{suffix}.csv", index=False)
    audit.to_csv(OUT_DIR / f"stationarity_audit{suffix}.csv", index=False)

    pass_n = int(df["window_check"].sum())
    print(
        f"Exp A DONE in {time.perf_counter() - t0:.1f}s | "
        f"stationary={pass_n}/{len(df)} ({100.0 * pass_n / max(1, len(df)):.2f}%)",
        flush=True,
    )


if __name__ == "__main__":
    main()
