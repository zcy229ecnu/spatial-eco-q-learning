"""Exp 1: High-resolution 2D (r_max, delta) phase diagrams & discontinuous-to-continuous boundary.

Runs quasi-static adiabatic UP (from equilibrated fluid-coexistence state) and DOWN (from
equilibrated healthy cooperative state) continuation ramps across two benchmark planes:
  - Plane I:  (alpha=0.1, gamma=0.9)   — sharp tricritical point around delta_TCP ~ 0.25-0.30
  - Plane II: (alpha=0.5, gamma=0.996) — tricritical point around delta_TCP ~ 0.03-0.05 in spiral regime

Records cooperation mean, environment mean, time-series variance (susceptibility chi_t = N*Var(fc)),
4th-order Binder cumulant U_4, S_0/S_1/S_2 occupancies, switch rate, and hysteresis gap at every point.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit, prange

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from spatial_eco_pgg.engine import (  # noqa: E402
    BLOCK,
    COST,
    EPSILON,
    R_MIN,
    SIDE,
    THETA,
    advance_eco_blocks,
    init_neighbor,
    initialize_regime_state,
    seed_numba,
)

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "results"


@njit(parallel=True)
def adiabatic_ramp_metrics_batch(
    q_init: np.ndarray,
    a_init: np.ndarray,
    s_init: np.ndarray,
    e_init: np.ndarray,
    neighbors: np.ndarray,
    alphas: np.ndarray,
    gammas: np.ndarray,
    deltas: np.ndarray,
    r_max_seq: np.ndarray,
    random_seeds: np.ndarray,
    step_rounds: int,
    burn_rounds: int,
    block: int = BLOCK,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray,
]:
    """Run adiabatic ramp with initial equilibration burn-in at r_max_seq[0].

    Returns 10 arrays of shape (n_runs, K):
      fc_mean, fc_var, fc_span, binder_u4, env_mean, env_span, p_s0, p_s1, p_s2, switch_rate.
    """
    n_runs = len(random_seeds)
    n_steps = len(r_max_seq)
    fc_mean = np.empty((n_runs, n_steps), dtype=np.float64)
    fc_var = np.empty((n_runs, n_steps), dtype=np.float64)
    fc_span = np.empty((n_runs, n_steps), dtype=np.float64)
    binder_u4 = np.empty((n_runs, n_steps), dtype=np.float64)
    env_mean = np.empty((n_runs, n_steps), dtype=np.float64)
    env_span = np.empty((n_runs, n_steps), dtype=np.float64)
    p_s0 = np.empty((n_runs, n_steps), dtype=np.float64)
    p_s1 = np.empty((n_runs, n_steps), dtype=np.float64)
    p_s2 = np.empty((n_runs, n_steps), dtype=np.float64)
    sw_rate = np.empty((n_runs, n_steps), dtype=np.float64)

    n_blocks = step_rounds // block
    half_b = n_blocks // 2

    for idx in prange(n_runs):
        seed_numba(random_seeds[idx])
        q = q_init[idx].copy()
        act = a_init[idx].copy()
        st = s_init[idx].copy()
        env = e_init[idx].copy()
        a_val = alphas[idx]
        g_val = gammas[idx]
        d_val = deltas[idx]

        # Extra equilibration at first r_max before starting the sweep
        if burn_rounds >= block:
            advance_eco_blocks(
                q, act, st, env, neighbors,
                a_val, g_val, EPSILON, THETA, d_val, 0.0,
                R_MIN, r_max_seq[0], COST, burn_rounds, block, False, False, burn_rounds,
            )

        for k in range(n_steps):
            rmx = r_max_seq[k]
            tr, _ = advance_eco_blocks(
                q, act, st, env, neighbors,
                a_val, g_val, EPSILON, THETA, d_val, 0.0,
                R_MIN, rmx, COST, step_rounds, block, False, False, step_rounds,
            )
            fc = tr[half_b:, 0]
            en = tr[half_b:, 1]
            mu = np.mean(fc)
            diff = fc - mu
            m2 = np.mean(diff * diff)
            m4 = np.mean(diff * diff * diff * diff)
            fc_mean[idx, k] = mu
            fc_var[idx, k] = m2
            fc_span[idx, k] = np.quantile(fc, 0.95) - np.quantile(fc, 0.05)
            binder_u4[idx, k] = (1.0 - m4 / (3.0 * m2 * m2)) if m2 > 1e-14 else 0.0
            env_mean[idx, k] = np.mean(en)
            env_span[idx, k] = np.quantile(en, 0.95) - np.quantile(en, 0.05)
            p_s0[idx, k] = np.mean(tr[half_b:, 2])
            p_s1[idx, k] = np.mean(tr[half_b:, 3])
            p_s2[idx, k] = np.mean(tr[half_b:, 4])
            sw_rate[idx, k] = np.mean(tr[half_b:, 5])

    return fc_mean, fc_var, fc_span, binder_u4, env_mean, env_span, p_s0, p_s1, p_s2, sw_rate


def run_plane(
    plane_name: str,
    alpha: float,
    gamma: float,
    deltas: np.ndarray,
    r_max_up: np.ndarray,
    seeds: list[int],
    side: int,
    step_rounds: int,
    burn_rounds: int,
) -> pd.DataFrame:
    n_agents = side * side
    neighbors = init_neighbor(n_agents, side)
    r_max_dn = r_max_up[::-1].copy()

    def _run_dir(direction: str, rseq: np.ndarray, init_mode: str, seed_offset: int) -> list[dict]:
        q_l, a_l, s_l, e_l = [], [], [], []
        d_l, sd_l = [], []
        for d in deltas:
            for s in seeds:
                q, a, st, env = initialize_regime_state(
                    neighbors, s + seed_offset, mode=init_mode,
                    r_min=R_MIN, r_max=float(rseq[0]), gamma=gamma,
                )
                q_l.append(q); a_l.append(a); s_l.append(st); e_l.append(env)
                d_l.append(float(d)); sd_l.append(int(s + seed_offset))
        n = len(d_l)
        out = adiabatic_ramp_metrics_batch(
            np.stack(q_l), np.stack(a_l), np.stack(s_l), np.stack(e_l),
            neighbors,
            np.full(n, alpha, dtype=np.float64),
            np.full(n, gamma, dtype=np.float64),
            np.array(d_l, dtype=np.float64),
            rseq,
            np.array(sd_l, dtype=np.int64),
            step_rounds, burn_rounds, BLOCK,
        )
        fc_m, fc_v, fc_sp, u4, en_m, en_sp, s0, s1, s2, sw = out
        rows = []
        for i in range(n):
            base_seed = sd_l[i] - seed_offset
            for k, rmx in enumerate(rseq):
                rows.append({
                    "plane": plane_name,
                    "side": side,
                    "alpha": alpha,
                    "gamma": gamma,
                    "delta": d_l[i],
                    "seed": base_seed,
                    "direction": direction,
                    "r_max": float(rmx),
                    "fc_mean": float(fc_m[i, k]),
                    "fc_var": float(fc_v[i, k]),
                    "chi_t": float(n_agents * fc_v[i, k]),
                    "fc_span": float(fc_sp[i, k]),
                    "binder_u4": float(u4[i, k]),
                    "env_mean": float(en_m[i, k]),
                    "env_span": float(en_sp[i, k]),
                    "p_s0": float(s0[i, k]),
                    "p_s1": float(s1[i, k]),
                    "p_s2": float(s2[i, k]),
                    "switch_rate": float(sw[i, k]),
                })
        return rows

    print(
        f"[{plane_name}] running {len(deltas)} deltas x {len(r_max_up)} r_max x {len(seeds)} seeds x 2 dirs "
        f"(step={step_rounds:,}, burn={burn_rounds:,})...",
        flush=True,
    )
    rows_up = _run_dir("up", r_max_up, "random", 0)
    rows_dn = _run_dir("down", r_max_dn, "high", 1000)
    return pd.DataFrame(rows_up + rows_dn)


def summarize_phase_2d(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    # Point-level 2D table (merged up & down)
    agg = df.groupby(["plane", "side", "alpha", "gamma", "delta", "r_max", "direction"]).agg(
        fc_mean=("fc_mean", "mean"),
        fc_seed_sd=("fc_mean", "std"),
        chi_t=("chi_t", "mean"),
        fc_span=("fc_span", "mean"),
        binder_u4=("binder_u4", "mean"),
        env_mean=("env_mean", "mean"),
        p_s0=("p_s0", "mean"),
        p_s1=("p_s1", "mean"),
        p_s2=("p_s2", "mean"),
        switch_rate=("switch_rate", "mean"),
    ).reset_index()

    up = agg[agg["direction"] == "up"].drop(columns=["direction"])
    dn = agg[agg["direction"] == "down"].drop(columns=["direction"])
    grid = pd.merge(up, dn, on=["plane", "side", "alpha", "gamma", "delta", "r_max"], suffixes=("_up", "_down"))
    grid["hyst_gap_fc"] = grid["fc_mean_down"] - grid["fc_mean_up"]
    grid["hyst_gap_env"] = grid["env_mean_down"] - grid["env_mean_up"]
    grid["fc_mid"] = 0.5 * (grid["fc_mean_up"] + grid["fc_mean_down"])
    grid["chi_t_max_dir"] = np.maximum(grid["chi_t_up"], grid["chi_t_down"])
    grid["binder_u4_min_dir"] = np.minimum(grid["binder_u4_up"], grid["binder_u4_down"])

    # Per-delta boundary & tricritical order parameters
    trapz_fn = getattr(np, "trapezoid", np.trapz)
    b_rows = []
    for (plane, side, alpha, gamma, delta), g in grid.groupby(["plane", "side", "alpha", "gamma", "delta"]):
        g = g.sort_values("r_max")
        r = g["r_max"].values
        fu = g["fc_mean_up"].values
        fd = g["fc_mean_down"].values
        gap = fd - fu

        # Linearly interpolate exact midpoint crossings f_C = 0.55 for spinodals
        def _cross(y: np.ndarray, thr: float = 0.55) -> float:
            idx = np.flatnonzero(y >= thr)
            if len(idx) == 0:
                return float("nan")
            j = int(idx[0])
            if j == 0:
                return float(r[0])
            frac = (thr - y[j - 1]) / max(1e-12, y[j] - y[j - 1])
            return float(r[j - 1] + frac * (r[j] - r[j - 1]))

        rc_up = _cross(fu, 0.55)
        rc_dn = _cross(fd, 0.55)
        width = float(rc_up - rc_dn) if np.isfinite(rc_up) and np.isfinite(rc_dn) else float("nan")
        area = float(trapz_fn(np.maximum(0.0, gap), r))
        max_gap = float(np.max(gap))
        r_max_gap = float(r[int(np.argmax(gap))])

        dr = np.diff(r)
        dfu = np.diff(fu)
        dfd = np.diff(fd)
        max_jump_up = float(np.max(dfu))
        max_jump_dn = float(np.max(dfd))
        max_slope_up = float(np.max(dfu / dr))
        max_slope_dn = float(np.max(dfd / dr))
        r_slope_mid = float(0.5 * (r[int(np.argmax((dfu + dfd) / (2 * dr)))] + r[int(np.argmax((dfu + dfd) / (2 * dr))) + 1]))

        # Compute hysteresis-based phase-transition classification
        is_first_order = bool(max_gap >= 0.08 and area >= 0.012)
        b_rows.append({
            "plane": plane,
            "side": int(side),
            "alpha": float(alpha),
            "gamma": float(gamma),
            "delta": float(delta),
            "rc_up_055": rc_up,
            "rc_down_055": rc_dn,
            "rc_mid_055": 0.5 * (rc_up + rc_dn),
            "hyst_width": width,
            "hyst_area": area,
            "max_hyst_gap": max_gap,
            "r_at_max_gap": r_max_gap,
            "max_jump_up": max_jump_up,
            "max_jump_down": max_jump_dn,
            "max_jump": max(max_jump_up, max_jump_dn),
            "max_slope_up": max_slope_up,
            "max_slope_down": max_slope_dn,
            "r_widom_slope": r_slope_mid,
            "chi_t_peak": float(g["chi_t_max_dir"].max()),
            "binder_u4_min": float(g["binder_u4_min_dir"].min()),
            "is_first_order": is_first_order,
        })
    return grid, pd.DataFrame(b_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    if args.smoke:
        d1 = np.array([0.05, 0.5], dtype=np.float64)
        r1 = np.array([4.5, 5.0, 5.5], dtype=np.float64)
        df1 = run_plane("a01_g09", 0.1, 0.9, d1, r1, [2026], side=16, step_rounds=6_000, burn_rounds=3_000)
        df2 = run_plane("a05_g996", 0.5, 0.996, d1, r1, [2026], side=16, step_rounds=6_000, burn_rounds=3_000)
        df_all = pd.concat([df1, df2], ignore_index=True)
    else:
        # Plane I: (alpha=0.1, gamma=0.9) — ultra-fine around delta_TCP in [0.15, 0.38] and r_max in [4.75, 5.25]
        deltas_g09 = np.array([
            0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.10, 0.13, 0.16,
            0.19, 0.22, 0.25, 0.28, 0.32, 0.38, 0.50, 0.70, 1.0,
        ], dtype=np.float64)
        rmax_g09 = np.array([
            4.0, 4.3, 4.5, 4.6, 4.7, 4.75, 4.8, 4.85, 4.9, 4.925, 4.95, 4.975,
            5.0, 5.025, 5.05, 5.075, 5.1, 5.15, 5.2, 5.3, 5.4, 5.5, 5.6, 5.8, 6.2,
        ], dtype=np.float64)
        df1 = run_plane(
            "a01_g09", 0.1, 0.9, deltas_g09, rmax_g09,
            seeds=[2026, 2027, 2028, 2029], side=SIDE, step_rounds=200_000, burn_rounds=100_000,
        )

        # Plane II: (alpha=0.5, gamma=0.996) — ultra-fine around delta_TCP in [0.01, 0.07] & spiral regime
        deltas_g996 = np.array([
            0.003, 0.006, 0.01, 0.015, 0.02, 0.025, 0.03, 0.035,
            0.04, 0.05, 0.07, 0.10, 0.20, 0.40, 0.70, 1.0,
        ], dtype=np.float64)
        rmax_g996 = np.array([
            3.6, 3.9, 4.1, 4.25, 4.35, 4.45, 4.5, 4.55, 4.6, 4.625, 4.65, 4.675,
            4.7, 4.725, 4.75, 4.8, 4.85, 4.95, 5.05, 5.2, 5.5, 6.0, 7.0,
        ], dtype=np.float64)
        df2 = run_plane(
            "a05_g996", 0.5, 0.996, deltas_g996, rmax_g996,
            seeds=[2026, 2027, 2028, 2029], side=SIDE, step_rounds=160_000, burn_rounds=80_000,
        )
        df_all = pd.concat([df1, df2], ignore_index=True)

    grid, boundaries = summarize_phase_2d(df_all)
    suffix = "_smoke" if args.smoke else ""
    df_all.to_csv(OUT_DIR / f"phase2d_per_seed{suffix}.csv", index=False)
    grid.to_csv(OUT_DIR / f"phase2d_grid_summary{suffix}.csv", index=False)
    boundaries.to_csv(OUT_DIR / f"phase2d_boundaries{suffix}.csv", index=False)

    print("\n=== PHASE BOUNDARIES & TRICRITICAL SUMMARY ===", flush=True)
    cols = ["plane", "delta", "rc_down_055", "rc_up_055", "hyst_width", "max_hyst_gap", "hyst_area", "max_jump", "chi_t_peak", "binder_u4_min", "is_first_order"]
    print(boundaries[cols].to_string(index=False), flush=True)
    print(f"Exp 1 DONE in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
