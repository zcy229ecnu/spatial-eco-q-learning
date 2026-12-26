"""P2 Exp 1: Network topology robustness (2D lattice, Watts-Strogatz small-world, random-regular, ER, BA).

Tests both constant-r (Santos et al.) PGG and degree-scaled-r pure-topology control across
benchmark high-gamma, fast-learning, myopic gamma=0, and strict social dilemma (r_max=4.8) regimes.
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
    barabasi_albert_csr,
    erdos_renyi_csr,
    graph_stats,
    init_neighbor,
    initialize_state,
    late_start,
    lattice_2d_csr,
    measure_trace,
    pack_graphs_for_batch,
    random_regular_csr,
    watts_strogatz_2d_csr,
)


HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "results"

WS_PROBS = (0.0, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0)
WS_SCALED_PROBS = (0.0, 0.01, 0.05, 0.25, 1.0)


def build_topology(topo: str, side: int, seed: int):
    n = side * side
    if topo == "lattice_2d":
        return lattice_2d_csr(side)
    if topo.startswith("ws_p"):
        p_val = float(topo.split("ws_p")[1])
        return watts_strogatz_2d_csr(side, p_val, seed=seed)
    if topo == "random_regular":
        return random_regular_csr(n, 4, seed=seed)
    if topo == "erdos_renyi":
        return erdos_renyi_csr(n, 4.0, seed=seed)
    if topo == "barabasi_albert":
        return barabasi_albert_csr(n, 2, seed=seed)
    raise ValueError(f"Unknown topology {topo!r}")


def summarize_graph_trace(tr: np.ndarray, block: int) -> dict[str, float | int | bool | str]:
    base = measure_trace(tr[:, :2], block=block)
    start = int(base["late_start"]) // block
    late = tr[start:]
    g0 = late[:, 2]
    g1 = late[:, 3]
    out = dict(base)
    out["fc_bulk_mean"] = float(np.nanmean(g0))
    out["fc_hub_mean"] = float(np.nanmean(g1))
    out["fc_bulk_span"] = float(np.nanquantile(g0, 0.95) - np.nanquantile(g0, 0.05)) if np.isfinite(g0).any() else float("nan")
    out["fc_hub_span"] = float(np.nanquantile(g1, 0.95) - np.nanquantile(g1, 0.05)) if np.isfinite(g1).any() else float("nan")
    out["p_s2_mean"] = float(late[:, 4].mean())
    out["switch_rate_mean"] = float(late[:, 5].mean())
    out["greedy_c_mean"] = float(late[:, 6].mean())
    return out


def run_specs(specs: list[dict], side: int, rounds: int, block: int) -> tuple[np.ndarray, list[dict]]:
    n = side * side
    dummy_neigh = init_neighbor(n, side)
    graphs = []
    q_list, a_list, s_list, e_list, tag_list = [], [], [], [], []
    g_cache: dict[tuple[str, int], object] = {}

    for sp in specs:
        key = (sp["topology"], int(sp["seed"]))
        if key not in g_cache:
            g_cache[key] = build_topology(sp["topology"], side, int(sp["seed"]) + 10_000)
        g = g_cache[key]
        graphs.append(g)
        q, a, s, e = initialize_state(dummy_neigh, int(sp["seed"]), fc0=0.5, env_init="uniform")
        q_list.append(q)
        a_list.append(a)
        s_list.append(s)
        e_list.append(e)
        # Group tag 1 = top-10% degree hubs (or degree > 4 when non-regular); tag 0 = bulk nodes
        deg = g.degrees
        if deg.max() > deg.min():
            cutoff = max(int(np.quantile(deg, 0.90)), int(deg.min()) + 1)
            tags = (deg >= cutoff).astype(np.int32)
        else:
            tags = (np.arange(n, dtype=np.int32) >= n // 2).astype(np.int32)
        tag_list.append(tags)

    indptrs, indices_flat, offsets = pack_graphs_for_batch(graphs)
    n_runs = len(specs)
    alpha_arrs = np.stack([np.full(n, float(sp["alpha"]), dtype=np.float64) for sp in specs])
    gamma_arrs = np.stack([np.full(n, float(sp["gamma"]), dtype=np.float64) for sp in specs])
    agent_types = np.full((n_runs, n), AGENT_Q_LEARNER, dtype=np.int32)

    traces = advance_graph_blocks_batch(
        np.stack(q_list), np.stack(a_list), np.stack(s_list), np.stack(e_list),
        indptrs, indices_flat, offsets,
        alpha_arrs, gamma_arrs, agent_types, np.stack(tag_list),
        np.full(n_runs, EPSILON, dtype=np.float64),
        np.full(n_runs, 0.5, dtype=np.float64),
        np.full(n_runs, THETA, dtype=np.float64),
        np.array([float(sp["delta"]) for sp in specs], dtype=np.float64),
        np.zeros(n_runs, dtype=np.float64),
        np.full(n_runs, 4.0, dtype=np.float64),
        np.array([float(sp["r_max"]) for sp in specs], dtype=np.float64),
        np.array([bool(sp["degree_scaled_r"]) for sp in specs], dtype=np.bool_),
        np.array([int(sp["seed"]) + 700_000 for sp in specs], dtype=np.int64),
        rounds, block, COST,
    )
    rows = [{**sp, **summarize_graph_trace(traces[k], block)} for k, sp in enumerate(specs)]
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
        ws_probs = (0.0, 0.05, 0.5)
        ws_scaled_probs = (0.0, 0.05)
        bench_seeds = [2026]
    else:
        ws_probs = WS_PROBS
        ws_scaled_probs = WS_SCALED_PROBS
        bench_seeds = args.seeds

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    # 0) Compute graph structural statistics across all topologies
    stat_rows = []
    for p in ws_probs:
        g = watts_strogatz_2d_csr(args.side, p, seed=12026)
        st = graph_stats(g)
        st["family"] = "watts_strogatz"
        st["p_rewire"] = p
        stat_rows.append(st)
    for topo in ("lattice_2d", "ws_p0.05", "random_regular", "erdos_renyi", "barabasi_albert"):
        g = build_topology(topo, args.side, seed=12026)
        st = graph_stats(g)
        st["family"] = topo
        st["p_rewire"] = 0.05 if topo == "ws_p0.05" else (0.0 if topo == "lattice_2d" else np.nan)
        stat_rows.append(st)
    pd.DataFrame(stat_rows).to_csv(OUT_DIR / "network_graph_stats.csv", index=False)

    # 1) Watts-Strogatz small-world rewiring sweep
    ws_regimes = (
        ("high_g_a01", 0.1, 0.996, 8.0, 0.1),
        ("high_g_a05", 0.5, 0.996, 8.0, 0.1),
        ("myopic_a03", 0.3, 0.0, 8.0, 0.1),
    )
    ws_specs: list[dict] = []
    ws_seeds = bench_seeds[:4]
    for rname, alpha, gamma, r_max, delta in ws_regimes:
        for p in ws_probs:
            for seed in ws_seeds:
                ws_specs.append(dict(
                    regime_name=rname, topology=f"ws_p{p:g}" if p > 0 else "lattice_2d",
                    p_rewire=p, alpha=alpha, gamma=gamma, r_max=r_max, delta=delta,
                    degree_scaled_r=False, seed=seed,
                ))
        for p in ws_scaled_probs:
            for seed in ws_seeds:
                ws_specs.append(dict(
                    regime_name=rname, topology=f"ws_p{p:g}" if p > 0 else "lattice_2d",
                    p_rewire=p, alpha=alpha, gamma=gamma, r_max=r_max, delta=delta,
                    degree_scaled_r=True, seed=seed,
                ))

    print(f"[P2 Exp 1A] Running {len(ws_specs)} Watts-Strogatz rewiring trajectories (N={args.side**2}, rounds={args.rounds:,})...", flush=True)
    tr_ws, rows_ws = run_specs(ws_specs, args.side, args.rounds, BLOCK)
    df_ws = pd.DataFrame(rows_ws)
    df_ws.to_csv(OUT_DIR / "network_ws_rewiring_per_seed.csv", index=False)
    grp_ws = ["regime_name", "degree_scaled_r", "p_rewire"]
    df_ws_sum = (
        df_ws.groupby(grp_ws, as_index=False)
        .agg(
            n_seeds=("seed", "count"),
            cooperation_mean=("cooperation_mean", "mean"),
            cooperation_span=("cooperation_span", "mean"),
            cooperation_span_sd=("cooperation_span", "std"),
            environment_mean=("environment_mean", "mean"),
            drops_per_100k=("drops_per_100k", "mean"),
            spectral_period_rounds=("spectral_period_rounds", "median"),
            near_periodic_frac=("near_periodic", "mean"),
            fc_bulk_mean=("fc_bulk_mean", "mean"),
            fc_hub_mean=("fc_hub_mean", "mean"),
        )
    )
    df_ws_sum.to_csv(OUT_DIR / "network_ws_rewiring_summary.csv", index=False)
    print(f"[P2 Exp 1A] Completed in {time.perf_counter() - t0:.1f}s.", flush=True)

    # 2) 5-Topology head-to-head benchmark (constant_r vs degree_scaled_r)
    t1 = time.perf_counter()
    topos = ("lattice_2d", "ws_p0.05", "random_regular", "erdos_renyi", "barabasi_albert")
    bench_regimes = (
        ("steady_a01_g01", 0.1, 0.1, 8.0, 0.1),
        ("low_g_a01_g09", 0.1, 0.9, 8.0, 0.1),
        ("high_g_a01_g996", 0.1, 0.996, 8.0, 0.1),
        ("high_g_a05_g996", 0.5, 0.996, 8.0, 0.1),
        ("myopic_a03_g00", 0.3, 0.0, 8.0, 0.1),
        ("dilemma_r48_d1", 0.1, 0.9, 4.8, 1.0),
    )
    b_specs: list[dict] = []
    for rname, alpha, gamma, r_max, delta in bench_regimes:
        for topo in topos:
            for scaled in (False, True):
                for seed in bench_seeds:
                    b_specs.append(dict(
                        regime_name=rname, topology=topo, alpha=alpha, gamma=gamma,
                        r_max=r_max, delta=delta, degree_scaled_r=scaled, seed=seed,
                    ))

    print(f"[P2 Exp 1B] Running {len(b_specs)} 5-topology benchmark trajectories...", flush=True)
    tr_b, rows_b = run_specs(b_specs, args.side, args.rounds, BLOCK)
    df_b = pd.DataFrame(rows_b)
    df_b.to_csv(OUT_DIR / "network_benchmark_per_seed.csv", index=False)
    df_b_sum = (
        df_b.groupby(["regime_name", "degree_scaled_r", "topology"], as_index=False)
        .agg(
            n_seeds=("seed", "count"),
            cooperation_mean=("cooperation_mean", "mean"),
            cooperation_span=("cooperation_span", "mean"),
            cooperation_span_sd=("cooperation_span", "std"),
            environment_mean=("environment_mean", "mean"),
            drops_per_100k=("drops_per_100k", "mean"),
            spectral_period_rounds=("spectral_period_rounds", "median"),
            near_periodic_frac=("near_periodic", "mean"),
            fc_bulk_mean=("fc_bulk_mean", "mean"),
            fc_hub_mean=("fc_hub_mean", "mean"),
            fc_bulk_span=("fc_bulk_span", "mean"),
            fc_hub_span=("fc_hub_span", "mean"),
            switch_rate_mean=("switch_rate_mean", "mean"),
        )
    )
    df_b_sum.to_csv(OUT_DIR / "network_benchmark_summary.csv", index=False)

    # Save representative late trajectories for seed=2026 across all 5 topologies at high_g_a01_g996 & myopic_a03_g00
    exemplars: dict[str, np.ndarray] = {}
    for k, sp in enumerate(b_specs):
        if sp["seed"] == bench_seeds[0] and sp["regime_name"] in ("high_g_a01_g996", "high_g_a05_g996", "myopic_a03_g00"):
            sc = "scaled" if sp["degree_scaled_r"] else "const"
            tag = f"{sp['regime_name']}_{sp['topology']}_{sc}"
            exemplars[tag] = tr_b[k, -min(4000, tr_b.shape[1]):].astype(np.float32)
    np.savez_compressed(OUT_DIR / "network_exemplars.npz", block=BLOCK, **exemplars)
    print(f"[P2 Exp 1B] Completed in {time.perf_counter() - t1:.1f}s. Total: {time.perf_counter() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
