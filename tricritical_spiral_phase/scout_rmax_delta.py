"""Fast cluster scout to map (r_max, delta) hysteresis & jump structure across 4 (alpha, gamma) regimes.

Compares BOTH:
  - independent `high` vs `random` vs `low_fluid` (n=0.2, fc0=0.2, Q=N(0,1)) initial conditions
  - adiabatic forward (r_max ramping up) vs backward (r_max ramping down) hysteresis loops!
"""

from __future__ import annotations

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
from spatial_eco_pgg.metrics import measure_eco_trace  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "results"


@njit(parallel=True)
def run_adiabatic_ramp_batch(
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
    block: int = BLOCK,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quasi-statically step r_max along r_max_seq[0..K-1], keeping exact (Q,a,s,n) between steps.

    Returns (fc_mean, env_mean, fc_span) each of shape (n_runs, K) measured over the second half
    of each step_rounds interval.
    """
    n_runs = len(random_seeds)
    n_steps = len(r_max_seq)
    fc_out = np.empty((n_runs, n_steps), dtype=np.float64)
    env_out = np.empty((n_runs, n_steps), dtype=np.float64)
    span_out = np.empty((n_runs, n_steps), dtype=np.float64)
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
        for k in range(n_steps):
            rmx = r_max_seq[k]
            tr, _ = advance_eco_blocks(
                q, act, st, env, neighbors,
                a_val, g_val, EPSILON, THETA, d_val, 0.0,
                R_MIN, rmx, COST, step_rounds, block, False, False, step_rounds,
            )
            late_fc = tr[half_b:, 0]
            late_env = tr[half_b:, 1]
            fc_out[idx, k] = np.mean(late_fc)
            env_out[idx, k] = np.mean(late_env)
            span_out[idx, k] = np.quantile(late_fc, 0.95) - np.quantile(late_fc, 0.05)
    return fc_out, env_out, span_out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    side = SIDE
    n_agents = side * side
    neighbors = init_neighbor(n_agents, side)

    presets = [
        ("a01_g01", 0.1, 0.1),
        ("a01_g09", 0.1, 0.9),
        ("a01_g996", 0.1, 0.996),
        ("a05_g996", 0.5, 0.996),
    ]
    deltas = np.array([0.005, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0], dtype=np.float64)
    rmax_up = np.array([
        3.8, 4.1, 4.3, 4.5, 4.6, 4.7, 4.75, 4.8, 4.85, 4.9, 4.95, 5.0,
        5.05, 5.1, 5.15, 5.2, 5.3, 5.4, 5.6, 5.8, 6.2,
    ], dtype=np.float64)
    rmax_down = rmax_up[::-1].copy()
    seeds = [2026, 2027]
    step_rounds = 180_000  # 180k per adiabatic step (3.78M total per ramp trajectory)

    meta = []
    q_list, a_list, s_list, e_list = [], [], [], []
    a_arr, g_arr, d_arr, seed_arr = [], [], [], []
    for pname, alpha, gamma in presets:
        for d in deltas:
            for s in seeds:
                # Forward ramp starts from random init at r_max=3.8
                q, a, st, env = initialize_regime_state(
                    neighbors, s, mode="random", r_min=R_MIN, r_max=float(rmax_up[0]), gamma=gamma,
                )
                meta.append((pname, alpha, gamma, float(d), s, "up"))
                q_list.append(q); a_list.append(a); s_list.append(st); e_list.append(env)
                a_arr.append(alpha); g_arr.append(gamma); d_arr.append(d); seed_arr.append(s)

                # Backward ramp starts from high cooperative init at r_max=6.2
                q2, a2, st2, env2 = initialize_regime_state(
                    neighbors, s + 100, mode="high", r_min=R_MIN, r_max=float(rmax_down[0]), gamma=gamma,
                )
                meta.append((pname, alpha, gamma, float(d), s, "down"))
                q_list.append(q2); a_list.append(a2); s_list.append(st2); e_list.append(env2)
                a_arr.append(alpha); g_arr.append(gamma); d_arr.append(d); seed_arr.append(s + 100)

    # Split up and down batches
    up_idx = [i for i, m in enumerate(meta) if m[5] == "up"]
    dn_idx = [i for i, m in enumerate(meta) if m[5] == "down"]

    def _run_subset(idxs, rseq):
        q_b = np.stack([q_list[i] for i in idxs])
        a_b = np.stack([a_list[i] for i in idxs])
        s_b = np.stack([s_list[i] for i in idxs])
        e_b = np.stack([e_list[i] for i in idxs])
        return run_adiabatic_ramp_batch(
            q_b, a_b, s_b, e_b, neighbors,
            np.array([a_arr[i] for i in idxs]),
            np.array([g_arr[i] for i in idxs]),
            np.array([d_arr[i] for i in idxs]),
            rseq,
            np.array([seed_arr[i] for i in idxs], dtype=np.int64),
            step_rounds, BLOCK,
        )

    print(f"Scout: {len(up_idx)} UP ramps + {len(dn_idx)} DOWN ramps x {len(rmax_up)} steps x {step_rounds:,} rds...", flush=True)
    fc_u, env_u, sp_u = _run_subset(up_idx, rmax_up)
    fc_d, env_d, sp_d = _run_subset(dn_idx, rmax_down)

    rows = []
    for loc_i, glob_i in enumerate(up_idx):
        pname, alpha, gamma, d, s, _ = meta[glob_i]
        for k, rmx in enumerate(rmax_up):
            rows.append(dict(preset=pname, alpha=alpha, gamma=gamma, delta=d, seed=s, direction="up",
                             r_max=float(rmx), fc=float(fc_u[loc_i, k]), env=float(env_u[loc_i, k]), span=float(sp_u[loc_i, k])))
    for loc_i, glob_i in enumerate(dn_idx):
        pname, alpha, gamma, d, s, _ = meta[glob_i]
        for k, rmx in enumerate(rmax_down):
            rows.append(dict(preset=pname, alpha=alpha, gamma=gamma, delta=d, seed=s, direction="down",
                             r_max=float(rmx), fc=float(fc_d[loc_i, k]), env=float(env_d[loc_i, k]), span=float(sp_d[loc_i, k])))

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "scout_adiabatic_ramps.csv", index=False)

    # Print crisp summary of hysteresis area, width, and max jump for every (preset, delta)!
    piv = df.groupby(["preset", "delta", "r_max", "direction"])["fc"].mean().unstack("direction").reset_index()
    piv["gap"] = piv["down"] - piv["up"]
    print("\n=== SCOUT HYSTERESIS & JUMP SUMMARY ===")
    for (pname, d), g in piv.groupby(["preset", "delta"]):
        g = g.sort_values("r_max")
        r = g["r_max"].values
        up = g["up"].values
        dn = g["down"].values
        gap = dn - up
        area = float(np.trapz(np.maximum(0.0, gap), r)) if hasattr(np, "trapz") else float(np.trapezoid(np.maximum(0.0, gap), r))
        max_gap = float(np.max(gap))
        max_jump_up = float(np.max(np.diff(up)))
        max_jump_dn = float(np.max(np.diff(dn)))
        r_jump_up = float(r[np.argmax(np.diff(up)) + 1])
        r_jump_dn = float(r[np.argmax(np.diff(dn))])
        print(
            f"{pname:8s} | delta={d:5.3f} | max_jump_up={max_jump_up:.3f} (@{r_jump_up:.2f}) | "
            f"max_jump_dn={max_jump_dn:.3f} (@{r_jump_dn:.2f}) | max_gap={max_gap:+.3f} | area={area:.4f}",
            flush=True,
        )
    print(f"Scout DONE in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
