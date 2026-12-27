"""Bonus check: Q-aligned initial cooperation fraction fc0_aligned in [0, 1].

In the original initialize_branch(), initial `action` (set by fc0) is overwritten at t=0 by
argmax(Q_0) before any payoff or environment update, making raw fc0 a dead parameter.
Here we initialize Q_0 so that fraction fc0_aligned of sites genuinely start with Q_0(s, C) > Q_0(s, D)
(using |N(0,1)| signed by the initial action), quantifying the true initial-cooperation basin effect
on both steady-state cooperation and L=50 spiral-wave nucleation.
"""

from __future__ import annotations

import sys
import time
from concurrent.futures import ThreadPoolExecutor
import os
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
    record_eco_fields_batch_full,
)
from run_nonlearning_osc_spirals_1 import summarize_spatial  # noqa: E402
from spatial_eco_pgg.engine import BLOCK, init_neighbor  # noqa: E402

OUT_DIR = HERE / "results"


def init_q_aligned(
    n_agents: int,
    seed: int,
    fc0: float,
    env_init: str | float = "uniform",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(int(seed))
    action = np.zeros(n_agents, dtype=np.int32)
    n_coop = max(0, min(n_agents, int(round(fc0 * n_agents))))
    if n_coop > 0:
        action[rng.permutation(n_agents)[:n_coop]] = 1

    # Draw two standard normals per (agent, state) and order them so argmax matches `action`
    raw = rng.standard_normal((n_agents, 3, 2))
    lo = np.minimum(raw[:, :, 0], raw[:, :, 1])
    hi = np.maximum(raw[:, :, 0], raw[:, :, 1])
    q = np.empty_like(raw)
    coop_mask = action == 1
    q[coop_mask, :, 1] = hi[coop_mask]
    q[coop_mask, :, 0] = lo[coop_mask]
    q[~coop_mask, :, 0] = hi[~coop_mask]
    q[~coop_mask, :, 1] = lo[~coop_mask]

    if isinstance(env_init, str) and env_init == "uniform":
        env = rng.random(n_agents)
    else:
        env = np.full(n_agents, float(env_init), dtype=np.float64)
    state = (env >= 1.0 / 3.0).astype(np.int32) + (env >= 2.0 / 3.0).astype(np.int32)
    return q, action, state, env


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    side = 50
    n_agents = side * side
    neighbors = init_neighbor(n_agents, side)
    fc0_grid = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0]
    seeds = list(range(2026, 2034))  # 8 seeds

    contexts = [
        ("a01_g01_base", 0.1, 0.1, 1.0, 8.0, "uniform"),
        ("a01_g09_rmax48", 0.1, 0.9, 1.0, 4.8, "uniform"),
        ("a05_g996_th1", 0.5, 0.996, 1.0, 8.0, "uniform"),
        ("a05_g996_th055", 0.5, 0.996, 0.55, 8.0, "uniform"),
    ]
    specs: list[dict[str, Any]] = []
    for ctx, a, g, th, rmx, env_i in contexts:
        for v in fc0_grid:
            for s in seeds:
                specs.append({
                    "param_name": "fc0_qaligned",
                    "context": ctx,
                    "param_value_str": str(v),
                    "param_value_num": float(v),
                    "seed": int(s),
                    **BASELINE,
                    "alpha": a,
                    "gamma": g,
                    "theta": th,
                    "r_max": rmx,
                    "env_init": env_i,
                    "fc0": float(v),
                })

    total_rounds = 600_000
    record_start = 420_000
    chunk_size = 24
    rows: list[dict[str, Any]] = []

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
        seed_arr = np.empty(m, dtype=np.int64)

        for i, sp in enumerate(chunk):
            qi, ai, si, ei = init_q_aligned(n_agents, sp["seed"], sp["fc0"], sp["env_init"])
            q[i] = qi
            actions[i] = ai
            states[i] = si
            env[i] = ei
            alphas[i] = sp["alpha"]
            gammas[i] = sp["gamma"]
            epsilons[i] = sp["epsilon"]
            thetas[i] = sp["theta"]
            deltas[i] = sp["delta"]
            diffusions[i] = sp["diffusion"]
            r_mins[i] = sp["r_min"]
            r_maxs[i] = sp["r_max"]
            costs[i] = sp["cost"]
            seed_arr[i] = sp["seed"]

        traces, counts, env_fields, greedy_occ = record_eco_fields_batch_full(
            q, actions, states, env, neighbors,
            alphas, gammas, epsilons, thetas, deltas, diffusions,
            r_mins, r_maxs, costs, seed_arr,
            total_rounds, record_start, BLOCK,
        )

        n_workers = max(1, min(m, int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 8))))

        def _post(idx_l: int) -> tuple[int, dict[str, Any]]:
            d_i, _ = analyze_spatial_run(
                traces[idx_l], counts[idx_l], env_fields[idx_l], greedy_occ[idx_l],
                side=side, total_rounds=total_rounds, record_start=record_start,
                block=BLOCK, capture_snapshot=False,
            )
            return idx_l, d_i

        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            res = list(pool.map(_post, range(m)))
        for i, diag in res:
            rows.append({**chunk[i], "side": side, "record_start": record_start, **diag})
        print(f"  [fc0_qaligned] finished {min(start + chunk_size, len(specs))}/{len(specs)}", flush=True)

    df = pd.DataFrame(rows)
    summary = summarize_spatial(df)
    df.to_csv(OUT_DIR / "fc0_qaligned_per_seed.csv", index=False)
    summary.to_csv(OUT_DIR / "fc0_qaligned_summary.csv", index=False)
    print(f"fc0_qaligned DONE in {time.perf_counter() - t0:.1f}s | runs={len(df)}", flush=True)


if __name__ == "__main__":
    main()
