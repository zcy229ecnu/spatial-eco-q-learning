"""P2 Exp 2: Population heterogeneity in learning parameters (alpha_i, gamma_i).

Tests:
  A) Continuous log-normal disorder sigma in (1 - gamma_i), alpha_i, and jointly in both.
  B) Bimodal two-subpopulation mixtures:
     - Pacemaker (gamma=0.996) vs Stabilizer (gamma=0.1) percolation / quenching threshold.
     - Fast (alpha=0.5) vs Slow (alpha=0.1) two-frequency entrainment at gamma=0.996.
     - Random vs spatially segregated half-lattice domain entrainment at 50/50 mix.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from spatial_eco_pgg import (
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

SIGMAS = (0.0, 0.15, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0)
FRACS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)


def build_agent_params(spec: dict, n: int, side: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(int(spec["seed"]) + 80_000)
    kind = spec["kind"]
    if kind == "gamma_disorder":
        alpha0 = float(spec["alpha0"])
        sigma = float(spec["sigma"])
        a_arr = np.full(n, alpha0, dtype=np.float64)
        om = np.clip(0.004 * np.exp(sigma * rng.standard_normal(n)), 5e-4, 0.99)
        g_arr = 1.0 - om
        score = a_arr / np.maximum(1e-6, 1.0 - g_arr)
        tags = (score >= np.median(score)).astype(np.int32)
    elif kind == "alpha_disorder":
        alpha0 = float(spec["alpha0"])
        sigma = float(spec["sigma"])
        a_arr = np.clip(alpha0 * np.exp(sigma * rng.standard_normal(n)), 0.005, 1.0)
        g_arr = np.full(n, 0.996, dtype=np.float64)
        tags = (a_arr >= np.median(a_arr)).astype(np.int32)
    elif kind == "joint_disorder":
        alpha0 = float(spec["alpha0"])
        sigma = float(spec["sigma"])
        a_arr = np.clip(alpha0 * np.exp(sigma * rng.standard_normal(n)), 0.005, 1.0)
        om = np.clip(0.004 * np.exp(sigma * rng.standard_normal(n)), 5e-4, 0.99)
        g_arr = 1.0 - om
        score = a_arr / np.maximum(1e-6, 1.0 - g_arr)
        tags = (score >= np.median(score)).astype(np.int32)
    elif kind in ("bimodal_gamma", "bimodal_alpha"):
        f1 = float(spec["frac1"])
        layout = str(spec["layout"])
        if layout == "stripe":
            tags = ((np.arange(n) % side) < int(round(f1 * side))).astype(np.int32)
        else:
            tags = np.zeros(n, dtype=np.int32)
            n1 = int(round(f1 * n))
            if n1 > 0:
                tags[rng.permutation(n)[:n1]] = 1
        if kind == "bimodal_gamma":
            a_arr = np.full(n, 0.1, dtype=np.float64)
            g_arr = np.where(tags == 1, 0.996, 0.1)
        else:
            a_arr = np.where(tags == 1, 0.5, 0.1)
            g_arr = np.full(n, 0.996, dtype=np.float64)
    else:
        raise ValueError(f"Unknown heterogeneity kind {kind!r}")
    return a_arr, g_arr, tags


def summarize_trace(tr: np.ndarray, block: int) -> dict[str, float | int | bool | str]:
    base = measure_trace(tr[:, :2], block=block)
    start = int(base["late_start"]) // block
    late = tr[start:]
    g0, g1 = late[:, 2], late[:, 3]
    out = dict(base)
    out["fc_sub0_mean"] = float(np.nanmean(g0)) if np.isfinite(g0).any() else float("nan")
    out["fc_sub1_mean"] = float(np.nanmean(g1)) if np.isfinite(g1).any() else float("nan")
    out["fc_sub0_span"] = float(np.nanquantile(g0, 0.95) - np.nanquantile(g0, 0.05)) if np.isfinite(g0).any() else float("nan")
    out["fc_sub1_span"] = float(np.nanquantile(g1, 0.95) - np.nanquantile(g1, 0.05)) if np.isfinite(g1).any() else float("nan")
    if np.isfinite(g0).all() and np.isfinite(g1).all():
        c0 = g0 - g0.mean()
        c1 = g1 - g1.mean()
        denom = float(np.sqrt(np.dot(c0, c0) * np.dot(c1, c1)))
        out["subpop_corr"] = float(np.dot(c0, c1) / denom) if denom > 1e-12 else 0.0
    else:
        out["subpop_corr"] = float("nan")
    return out


def run_batch(specs: list[dict], side: int, rounds: int, block: int) -> tuple[np.ndarray, list[dict]]:
    n = side * side
    g_lat = lattice_2d_csr(side)
    neigh = init_neighbor(n, side)
    n_runs = len(specs)
    indptrs, indices_flat, offsets = pack_graphs_for_batch([g_lat] * n_runs)

    q_l, a_l, s_l, e_l, al_l, gm_l, tg_l = [], [], [], [], [], [], []
    for sp in specs:
        q, a, s, e = initialize_state(neigh, int(sp["seed"]), fc0=0.5, env_init="uniform")
        al, gm, tg = build_agent_params(sp, n, side)
        q_l.append(q); a_l.append(a); s_l.append(s); e_l.append(e)
        al_l.append(al); gm_l.append(gm); tg_l.append(tg)

    traces = advance_graph_blocks_batch(
        np.stack(q_l), np.stack(a_l), np.stack(s_l), np.stack(e_l),
        indptrs, indices_flat, offsets,
        np.stack(al_l), np.stack(gm_l),
        np.full((n_runs, n), AGENT_Q_LEARNER, dtype=np.int32),
        np.stack(tg_l),
        np.full(n_runs, EPSILON, dtype=np.float64),
        np.full(n_runs, 0.5, dtype=np.float64),
        np.full(n_runs, THETA, dtype=np.float64),
        np.full(n_runs, 0.1, dtype=np.float64),
        np.zeros(n_runs, dtype=np.float64),
        np.full(n_runs, 4.0, dtype=np.float64),
        np.full(n_runs, 8.0, dtype=np.float64),
        np.zeros(n_runs, dtype=np.bool_),
        np.array([int(sp["seed"]) + 800_000 for sp in specs], dtype=np.int64),
        rounds, block, COST,
    )
    rows = [{**sp, **summarize_trace(traces[k], block)} for k, sp in enumerate(specs)]
    return traces, rows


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
        sigmas = (0.0, 0.5, 1.5)
        fracs = (0.0, 0.5, 1.0)
    else:
        sigmas = SIGMAS
        fracs = FRACS

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    # 1) Continuous log-normal disorder sweep
    d_specs: list[dict] = []
    for label, kind, alpha0 in (
        ("gamma_a01", "gamma_disorder", 0.1),
        ("gamma_a05", "gamma_disorder", 0.5),
        ("alpha_a01", "alpha_disorder", 0.1),
        ("joint_a01", "joint_disorder", 0.1),
    ):
        for sigma in sigmas:
            for seed in args.seeds:
                d_specs.append(dict(
                    series=label, kind=kind, alpha0=alpha0, sigma=sigma,
                    frac1=np.nan, layout="random", seed=seed,
                ))
    print(f"[P2 Exp 2A] Running {len(d_specs)} continuous parameter-disorder trajectories...", flush=True)
    tr_d, rows_d = run_batch(d_specs, args.side, args.rounds, BLOCK)
    df_d = pd.DataFrame(rows_d)
    df_d.to_csv(OUT_DIR / "hetero_disorder_per_seed.csv", index=False)
    df_d_sum = (
        df_d.groupby(["series", "kind", "alpha0", "sigma"], as_index=False)
        .agg(
            n_seeds=("seed", "count"),
            cooperation_mean=("cooperation_mean", "mean"),
            cooperation_span=("cooperation_span", "mean"),
            cooperation_span_sd=("cooperation_span", "std"),
            drops_per_100k=("drops_per_100k", "mean"),
            spectral_period_rounds=("spectral_period_rounds", "median"),
            near_periodic_frac=("near_periodic", "mean"),
            fc_sub0_span=("fc_sub0_span", "mean"),
            fc_sub1_span=("fc_sub1_span", "mean"),
            subpop_corr=("subpop_corr", "mean"),
        )
    )
    df_d_sum.to_csv(OUT_DIR / "hetero_disorder_summary.csv", index=False)
    print(f"[P2 Exp 2A] Completed in {time.perf_counter() - t0:.1f}s.", flush=True)

    # 2) Bimodal two-subpopulation mixing
    t1 = time.perf_counter()
    b_specs: list[dict] = []
    for kind in ("bimodal_gamma", "bimodal_alpha"):
        for f1 in fracs:
            for seed in args.seeds:
                b_specs.append(dict(
                    series=kind, kind=kind, alpha0=0.1, sigma=0.0,
                    frac1=f1, layout="random", seed=seed,
                ))
        # Spatial stripe separation check at 50/50
        for seed in args.seeds:
            b_specs.append(dict(
                series=f"{kind}_stripe", kind=kind, alpha0=0.1, sigma=0.0,
                frac1=0.5, layout="stripe", seed=seed,
            ))
    print(f"[P2 Exp 2B] Running {len(b_specs)} bimodal population-mix trajectories...", flush=True)
    tr_b, rows_b = run_batch(b_specs, args.side, args.rounds, BLOCK)
    df_b = pd.DataFrame(rows_b)
    df_b.to_csv(OUT_DIR / "hetero_bimodal_per_seed.csv", index=False)
    df_b_sum = (
        df_b.groupby(["series", "kind", "layout", "frac1"], as_index=False)
        .agg(
            n_seeds=("seed", "count"),
            cooperation_mean=("cooperation_mean", "mean"),
            cooperation_span=("cooperation_span", "mean"),
            cooperation_span_sd=("cooperation_span", "std"),
            drops_per_100k=("drops_per_100k", "mean"),
            spectral_period_rounds=("spectral_period_rounds", "median"),
            near_periodic_frac=("near_periodic", "mean"),
            fc_sub0_mean=("fc_sub0_mean", "mean"),
            fc_sub1_mean=("fc_sub1_mean", "mean"),
            fc_sub0_span=("fc_sub0_span", "mean"),
            fc_sub1_span=("fc_sub1_span", "mean"),
            subpop_corr=("subpop_corr", "mean"),
        )
    )
    df_b_sum.to_csv(OUT_DIR / "hetero_bimodal_summary.csv", index=False)

    # Save exemplar traces for seed=2026
    exemplars: dict[str, np.ndarray] = {}
    for k, sp in enumerate(d_specs):
        if sp["seed"] == args.seeds[0] and sp["series"] == "gamma_a01" and sp["sigma"] in (0.0, 0.5, 1.0, 2.0):
            exemplars[f"dis_g_s{str(sp['sigma']).replace('.', 'p')}"] = tr_d[k, -min(4000, tr_d.shape[1]):].astype(np.float32)
    for k, sp in enumerate(b_specs):
        if sp["seed"] == args.seeds[0] and sp["frac1"] in (0.2, 0.5, 0.8):
            exemplars[f"{sp['series']}_f{str(sp['frac1']).replace('.', 'p')}"] = tr_b[k, -min(4000, tr_b.shape[1]):].astype(np.float32)
    np.savez_compressed(OUT_DIR / "hetero_exemplars.npz", block=BLOCK, **exemplars)
    print(f"[P2 Exp 2B] Completed in {time.perf_counter() - t1:.1f}s. Total: {time.perf_counter() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
