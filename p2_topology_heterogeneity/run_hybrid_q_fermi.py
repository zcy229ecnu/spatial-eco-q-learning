"""P2 Exp 3: Hybrid Q-learning + Fermi social imitator populations.

Scans Fermi imitator fraction phi_Fermi in [0, 1] across:
  - High-gamma benchmark oscillations (alpha=0.1, gamma=0.996) at K in {0.1, 0.5, 2.0}
  - Fast-learning wave oscillations (alpha=0.5, gamma=0.996, K=0.5)
  - Strict social dilemma (r_max=4.8, delta=1.0) at gamma in {0.9, 0.996}
Tracks separate cooperation trajectories for Q-learners (fc_q) and Fermi imitators (fc_fermi).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from spatial_eco_pgg import (
    AGENT_FERMI_IMITATOR,
    AGENT_Q_LEARNER,
    BLOCK,
    COST,
    EPSILON,
    SIDE,
    THETA,
    advance_graph_blocks_batch,
    init_neighbor,
    initialize_state,
    lattice_2d_csr,
    measure_trace,
    pack_graphs_for_batch,
)


HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "results"

FERMI_FRACS = (0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.75, 0.9, 1.0)
REGIMES = (
    # name, alpha, gamma, r_max, delta, fermi_k
    ("high_g_a01_K01", 0.1, 0.996, 8.0, 0.1, 0.1),
    ("high_g_a01_K05", 0.1, 0.996, 8.0, 0.1, 0.5),
    ("high_g_a01_K20", 0.1, 0.996, 8.0, 0.1, 2.0),
    ("high_g_a05_K05", 0.5, 0.996, 8.0, 0.1, 0.5),
    ("dilemma_r48_g09", 0.1, 0.9, 4.8, 1.0, 0.5),
    ("dilemma_r48_g996", 0.1, 0.996, 4.8, 1.0, 0.5),
)


def summarize_hybrid(tr: np.ndarray, block: int) -> dict[str, float | int | bool | str]:
    base = measure_trace(tr[:, :2], block=block)
    start = int(base["late_start"]) // block
    late = tr[start:]
    fq = late[:, 2]
    ff = late[:, 3]
    out = dict(base)
    out["fc_q_mean"] = float(np.nanmean(fq)) if np.isfinite(fq).any() else float("nan")
    out["fc_fermi_mean"] = float(np.nanmean(ff)) if np.isfinite(ff).any() else float("nan")
    out["fc_q_span"] = float(np.nanquantile(fq, 0.95) - np.nanquantile(fq, 0.05)) if np.isfinite(fq).any() else float("nan")
    out["fc_fermi_span"] = float(np.nanquantile(ff, 0.95) - np.nanquantile(ff, 0.05)) if np.isfinite(ff).any() else float("nan")
    out["p_s2_mean"] = float(late[:, 4].mean())
    out["switch_rate_mean"] = float(late[:, 5].mean())
    if np.isfinite(fq).all() and np.isfinite(ff).all():
        cq = fq - fq.mean()
        cf = ff - ff.mean()
        denom = float(np.sqrt(np.dot(cq, cq) * np.dot(cf, cf)))
        out["q_fermi_corr"] = float(np.dot(cq, cf) / denom) if denom > 1e-12 else 0.0
    else:
        out["q_fermi_corr"] = float("nan")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=600_000)
    parser.add_argument("--side", type=int, default=SIDE)
    parser.add_argument("--seeds", type=int, nargs="+", default=[2026, 2027, 2028, 2029, 2030])
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.smoke:
        args.rounds = 12_000
        args.side = 16
        args.seeds = [2026]
        fermi_fracs = (0.0, 0.3, 1.0)
        regimes = (REGIMES[1], REGIMES[4])
    else:
        fermi_fracs = FERMI_FRACS
        regimes = REGIMES

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    n = args.side * args.side
    g_lat = lattice_2d_csr(args.side)
    neigh = init_neighbor(n, args.side)

    specs: list[dict] = []
    for rname, alpha, gamma, r_max, delta, fk in regimes:
        for phi in fermi_fracs:
            for seed in args.seeds:
                specs.append(dict(
                    regime_name=rname, alpha=alpha, gamma=gamma,
                    r_max=r_max, delta=delta, fermi_k=fk,
                    phi_fermi=phi, seed=seed,
                ))

    n_runs = len(specs)
    print(f"[P2 Exp 3] Running {n_runs} hybrid Q+Fermi trajectories (L={args.side}, rounds={args.rounds:,})...", flush=True)
    indptrs, indices_flat, offsets = pack_graphs_for_batch([g_lat] * n_runs)
    q_l, a_l, s_l, e_l, al_l, gm_l, tp_l = [], [], [], [], [], [], []
    for sp in specs:
        q, a, s, e = initialize_state(neigh, int(sp["seed"]), fc0=0.5, env_init="uniform")
        rng = np.random.default_rng(int(sp["seed"]) + 90_000)
        types = np.full(n, AGENT_Q_LEARNER, dtype=np.int32)
        n_fermi = int(round(float(sp["phi_fermi"]) * n))
        if n_fermi > 0:
            types[rng.permutation(n)[:n_fermi]] = AGENT_FERMI_IMITATOR
        q_l.append(q); a_l.append(a); s_l.append(s); e_l.append(e)
        al_l.append(np.full(n, float(sp["alpha"]), dtype=np.float64))
        gm_l.append(np.full(n, float(sp["gamma"]), dtype=np.float64))
        tp_l.append(types)

    agent_types = np.stack(tp_l)
    # group_tag == agent_type => group0 = Q-learners, group1 = Fermi imitators
    traces = advance_graph_blocks_batch(
        np.stack(q_l), np.stack(a_l), np.stack(s_l), np.stack(e_l),
        indptrs, indices_flat, offsets,
        np.stack(al_l), np.stack(gm_l), agent_types, agent_types.copy(),
        np.full(n_runs, EPSILON, dtype=np.float64),
        np.array([float(sp["fermi_k"]) for sp in specs], dtype=np.float64),
        np.full(n_runs, THETA, dtype=np.float64),
        np.array([float(sp["delta"]) for sp in specs], dtype=np.float64),
        np.zeros(n_runs, dtype=np.float64),
        np.full(n_runs, 4.0, dtype=np.float64),
        np.array([float(sp["r_max"]) for sp in specs], dtype=np.float64),
        np.zeros(n_runs, dtype=np.bool_),
        np.array([int(sp["seed"]) + 900_000 for sp in specs], dtype=np.int64),
        args.rounds, BLOCK, COST,
    )

    rows = [{**sp, **summarize_hybrid(traces[k], BLOCK)} for k, sp in enumerate(specs)]
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "hybrid_q_fermi_per_seed.csv", index=False)

    df_sum = (
        df.groupby(["regime_name", "alpha", "gamma", "r_max", "delta", "fermi_k", "phi_fermi"], as_index=False)
        .agg(
            n_seeds=("seed", "count"),
            cooperation_mean=("cooperation_mean", "mean"),
            cooperation_span=("cooperation_span", "mean"),
            cooperation_span_sd=("cooperation_span", "std"),
            environment_mean=("environment_mean", "mean"),
            drops_per_100k=("drops_per_100k", "mean"),
            spectral_period_rounds=("spectral_period_rounds", "median"),
            near_periodic_frac=("near_periodic", "mean"),
            fc_q_mean=("fc_q_mean", "mean"),
            fc_fermi_mean=("fc_fermi_mean", "mean"),
            fc_q_span=("fc_q_span", "mean"),
            fc_fermi_span=("fc_fermi_span", "mean"),
            q_fermi_corr=("q_fermi_corr", "mean"),
            switch_rate_mean=("switch_rate_mean", "mean"),
        )
    )
    df_sum.to_csv(OUT_DIR / "hybrid_q_fermi_summary.csv", index=False)

    exemplars: dict[str, np.ndarray] = {}
    for k, sp in enumerate(specs):
        if sp["seed"] == args.seeds[0] and sp["regime_name"] in ("high_g_a01_K05", "dilemma_r48_g09", "dilemma_r48_g996"):
            if sp["phi_fermi"] in (0.0, 0.1, 0.2, 0.4, 0.6, 1.0):
                tag = f"{sp['regime_name']}_phi{str(sp['phi_fermi']).replace('.', 'p')}"
                exemplars[tag] = traces[k, -min(4000, traces.shape[1]):].astype(np.float32)
    np.savez_compressed(OUT_DIR / "hybrid_exemplars.npz", block=BLOCK, **exemplars)
    print(f"[P2 Exp 3] Completed in {time.perf_counter() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
