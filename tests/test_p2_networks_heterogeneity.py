"""Unit and regression tests for P2 network topologies, heterogeneity, hybrid Q+Fermi, and refactor."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from spatial_eco_pgg import (
    AGENT_FERMI_IMITATOR,
    AGENT_Q_LEARNER,
    BLOCK,
    advance_at_gamma,
    advance_at_gamma_with_greedy,
    advance_at_gamma_with_switches,
    advance_blocks,
    advance_graph_blocks,
    advance_graph_blocks_batch,
    barabasi_albert_csr,
    erdos_renyi_csr,
    graph_stats,
    init_neighbor,
    initialize_branch_legacy,
    initialize_legacy,
    initialize_state,
    lattice_2d_csr,
    pack_graphs_for_batch,
    random_regular_csr,
    seed_numba,
    watts_strogatz_2d_csr,
)


REPO_ROOT = Path(__file__).resolve().parent.parent


def _assert_simple_undirected_connected(g):
    n = g.n_nodes
    assert len(g.indptr) == n + 1
    assert g.indptr[0] == 0 and g.indptr[-1] == len(g.indices)
    adj = [set(g.indices[g.indptr[i] : g.indptr[i + 1]].tolist()) for i in range(n)]
    for u in range(n):
        assert u not in adj[u], f"Self-loop at {u}"
        assert len(adj[u]) == g.degrees[u]
        assert g.degrees[u] >= 1, f"Isolated node {u}"
        for v in adj[u]:
            assert u in adj[v], f"Asymmetric edge ({u}, {v})"
    # BFS connectivity check
    seen = {0}
    stack = [0]
    while stack:
        u = stack.pop()
        for v in adj[u]:
            if v not in seen:
                seen.add(v)
                stack.append(v)
    assert len(seen) == n, f"Disconnected graph {g.name}: {len(seen)}/{n}"


def test_all_five_network_generators_valid():
    """All 5 network families produce simple, undirected, connected graphs with <k> ~ 4."""
    side = 12
    n = side * side
    g_lat = lattice_2d_csr(side)
    g_ws = watts_strogatz_2d_csr(side, 0.1, seed=2026)
    g_rr = random_regular_csr(n, 4, seed=2026)
    g_er = erdos_renyi_csr(n, 4.0, seed=2026)
    g_ba = barabasi_albert_csr(n, 2, seed=2026)

    for g in (g_lat, g_ws, g_rr, g_er, g_ba):
        _assert_simple_undirected_connected(g)

    s_lat = graph_stats(g_lat)
    s_ws = graph_stats(g_ws)
    s_rr = graph_stats(g_rr)
    s_er = graph_stats(g_er)
    s_ba = graph_stats(g_ba)

    assert s_lat["mean_k"] == pytest.approx(4.0)
    assert s_rr["mean_k"] == pytest.approx(4.0) and s_rr["k_min"] == 4 and s_rr["k_max"] == 4
    assert s_ws["mean_k"] == pytest.approx(4.0, abs=0.05)
    assert s_er["mean_k"] == pytest.approx(4.0, abs=0.05)
    assert s_ba["mean_k"] == pytest.approx(4.0, abs=0.1)
    assert s_ws["avg_shortest_path"] < s_lat["avg_shortest_path"]
    assert s_ba["heterogeneity_k2_over_k2bar"] > 1.5
    assert s_ba["k_max"] >= 15


def test_csr_graph_kernel_matches_lattice_advance_blocks():
    """advance_graph_blocks on lattice_2d_csr matches advance_blocks to machine precision."""
    side = 12
    n = side * side
    neigh = init_neighbor(n, side)
    g_lat = lattice_2d_csr(side)
    q1, a1, s1, e1 = initialize_legacy(neigh, 2026)
    q2, a2, s2, e2 = q1.copy(), a1.copy(), s1.copy(), e1.copy()

    seed_numba(555)
    tr_base = advance_blocks(
        q1, a1, s1, e1, neigh, 0.1, 0.99, 0.01, 1.0, 0.1, 0.05, 4.0, 8.0, 1.0, 1000, 50
    )
    seed_numba(555)
    tr_csr = advance_graph_blocks(
        q2, a2, s2, e2, g_lat.indptr, g_lat.indices,
        np.full(n, 0.1), np.full(n, 0.99),
        np.full(n, AGENT_Q_LEARNER, dtype=np.int32),
        (np.arange(n, dtype=np.int32) >= n // 2).astype(np.int32),
        0.01, 0.5, 1.0, 0.1, 0.05, 4.0, 8.0, 1.0, 1000, 50, False,
    )
    np.testing.assert_allclose(tr_csr[:, :2], tr_base, rtol=1e-12, atol=1e-12)
    # Subpopulation weighted mean matches overall cooperation exactly
    np.testing.assert_allclose(0.5 * (tr_csr[:, 2] + tr_csr[:, 3]), tr_csr[:, 0], atol=1e-12)
    # On 4-regular lattice, degree_scaled_r=True must give identical results to False
    q3, a3, s3, e3 = initialize_legacy(neigh, 2026)
    seed_numba(555)
    tr_scaled = advance_graph_blocks(
        q3, a3, s3, e3, g_lat.indptr, g_lat.indices,
        np.full(n, 0.1), np.full(n, 0.99),
        np.full(n, AGENT_Q_LEARNER, dtype=np.int32),
        np.zeros(n, dtype=np.int32),
        0.01, 0.5, 1.0, 0.1, 0.05, 4.0, 8.0, 1.0, 1000, 50, True,
    )
    np.testing.assert_allclose(tr_scaled[:, :2], tr_csr[:, :2], rtol=1e-12, atol=1e-12)


def test_heterogeneous_batch_and_hybrid_fermi_physics():
    """Verify batch runner across distinct graphs and Fermi imitator selection direction."""
    side = 12
    n = side * side
    graphs = [lattice_2d_csr(side), barabasi_albert_csr(n, 2, seed=2026)]
    indptrs, indices_flat, offsets = pack_graphs_for_batch(graphs)

    # Pure Fermi at r_max=8 (n=1, delta=0 => C strictly dominant) vs r_max=2 (D strictly dominant)
    neigh = init_neighbor(n, side)
    inits = [initialize_state(neigh, 2026 + k, env_init="healthy") for k in range(2)]
    q = np.stack([x[0] for x in inits])
    a = np.stack([x[1] for x in inits])
    s = np.stack([x[2] for x in inits])
    e = np.stack([x[3] for x in inits])

    traces = advance_graph_blocks_batch(
        q, a, s, e, indptrs, indices_flat, offsets,
        np.full((2, n), 0.1), np.full((2, n), 0.9),
        np.full((2, n), AGENT_FERMI_IMITATOR, dtype=np.int32),
        np.zeros((2, n), dtype=np.int32),
        np.full(2, 0.01), np.full(2, 0.5),
        np.full(2, 1.0), np.zeros(2), np.zeros(2),
        np.array([4.0, 2.0]), np.array([8.0, 2.0]),
        np.zeros(2, dtype=np.bool_),
        np.array([1001, 1002], dtype=np.int64),
        rounds=2500, block=50,
    )
    # At r=8 pure Fermi reaches near-full cooperation; at r=2 pure Fermi collapses to defection
    assert traces[0, -10:, 0].mean() > 0.95
    assert traces[1, -10:, 0].mean() < 0.05


def test_legacy_compat_matches_core_and_no_nbformat_exec_hacks():
    """Verify legacy_compat matches advance_blocks bitwise and ZERO repo scripts use nbformat+exec."""
    side = 12
    neigh = init_neighbor(side * side, side)
    q1, a1, s1, e1 = initialize_branch_legacy(neigh, 0.5, 2026)
    q2, a2, s2, e2 = q1.copy(), a1.copy(), s1.copy(), e1.copy()
    q3, a3, s3, e3 = q1.copy(), a1.copy(), s1.copy(), e1.copy()

    seed_numba(77)
    tr_core = advance_blocks(
        q1, a1, s1, e1, neigh, 0.1, 0.9, 0.01, 1.0, 0.1, 0.0, 4.0, 8.0, 1.0, 500, 50
    )
    seed_numba(77)
    fc, s0, s2, env_t, _, _ = advance_at_gamma(
        q2, a2, s2, e2, neigh, 0.9, 1.0, 0.1, 0.0, 0.01, 0.1, 4.0, 8.0, 1.0, 500,
        np.empty(0, dtype=np.int64),
    )
    seed_numba(77)
    fc_sw, _, _, env_sw, _, _, sw = advance_at_gamma_with_switches(
        q3, a3, s3, e3, neigh, 0.9, 1.0, 0.1, 0.0, 0.01, 0.1, 4.0, 8.0, 1.0, 500,
        np.empty(0, dtype=np.int64),
    )
    np.testing.assert_allclose(fc.reshape(-1, 50).mean(axis=1), tr_core[:, 0], atol=1e-12)
    np.testing.assert_allclose(env_t.reshape(-1, 50).mean(axis=1), tr_core[:, 1], atol=1e-12)
    np.testing.assert_array_equal(fc_sw, fc)
    assert np.all((sw >= 0.0) & (sw <= 1.0))

    # Verify greedy variant too
    q4, a4, s4, e4 = initialize_branch_legacy(neigh, 0.5, 2026)
    seed_numba(77)
    res_g = advance_at_gamma_with_greedy(
        q4, a4, s4, e4, neigh, 0.9, 1.0, 0.1, 0.0, 0.01, 0.1, 4.0, 8.0, 1.0, 500,
        np.array([250, 500], dtype=np.int64), 250,
    )
    np.testing.assert_array_equal(res_g[0], fc)
    assert res_g[6].shape == (250,)

    # Audit every non-test Python script outside .venv for legacy nbformat+exec notebook hacks
    import ast
    offenders = []
    for p in sorted(REPO_ROOT.rglob("*.py")):
        if ".venv" in p.parts or "tests" in p.parts:
            continue
        tree = ast.parse(p.read_text(encoding="utf-8", errors="ignore"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import) and any(alias.name == "nbformat" for alias in node.names):
                offenders.append(p.relative_to(REPO_ROOT).as_posix())
            elif isinstance(node, ast.ImportFrom) and node.module == "nbformat":
                offenders.append(p.relative_to(REPO_ROOT).as_posix())
    assert offenders == [], f"Legacy nbformat+exec scripts still present: {offenders}"

    # Verify all refactored legacy scripts import cleanly without reading any notebook
    for rel in (
        "coexistence_current/check_coexistence.py",
        "delta1_current/compare_delta.py",
        "periodic_theta1/periodic_search.py",
        "ratio_transition_current/scan_ratio.py",
        "snapshots_gamma09/run_case.py",
        "snapshots_gamma09/diagnose_oscillation.py",
        "plot_spatial_patterns.py",
    ):
        mod_path = REPO_ROOT / rel
        spec = importlib.util.spec_from_file_location(mod_path.stem + "_test_import", mod_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
