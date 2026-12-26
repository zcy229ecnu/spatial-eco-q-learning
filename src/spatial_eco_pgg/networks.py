"""General network topologies (CSR), graph diagnostics, and heterogeneous/hybrid PGG kernels.

Supports:
- 2D periodic square lattice, Watts-Strogatz 2D small-world rewiring, k-regular random graphs,
  Erdos-Renyi random graphs, and Barabasi-Albert scale-free networks (all matched to <k> = 4).
- Arbitrary degree-heterogeneous overlapping public goods groups under both constant synergy r_j
  and group-size-scaled synergy r_eff = r_j * (k_j + 1) / 5.
- Per-agent learning parameter heterogeneity (alpha_i, gamma_i) and hybrid Q-learning + Fermi
  social imitator populations with separate subpopulation telemetry.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math

import numpy as np
from numba import njit, prange

from .engine import BLOCK, COST, DELTA, DIFFUSION, EPSILON, R_MAX, R_MIN, THETA, init_neighbor, seed_numba


AGENT_Q_LEARNER = 0
AGENT_FERMI_IMITATOR = 1


@dataclass(frozen=True)
class CSRGraph:
    """Undirected simple graph stored in Compressed Sparse Row (CSR) format."""

    name: str
    n_nodes: int
    indptr: np.ndarray
    indices: np.ndarray
    degrees: np.ndarray


def _adj_sets_to_csr(adj: list[set[int]], name: str) -> CSRGraph:
    n = len(adj)
    indptr = np.empty(n + 1, dtype=np.int32)
    degrees = np.empty(n, dtype=np.int32)
    indptr[0] = 0
    edge_chunks = []
    for i, nbrs in enumerate(adj):
        arr = np.fromiter(sorted(nbrs), dtype=np.int32, count=len(nbrs))
        degrees[i] = len(arr)
        indptr[i + 1] = indptr[i] + len(arr)
        edge_chunks.append(arr)
    indices = np.concatenate(edge_chunks) if edge_chunks else np.empty(0, dtype=np.int32)
    return CSRGraph(name=name, n_nodes=n, indptr=indptr, indices=indices, degrees=degrees)


def lattice_2d_csr(side: int) -> CSRGraph:
    """Exact 2D periodic square lattice (k = 4) preserving init_neighbor ordering."""
    n = side * side
    neigh = init_neighbor(n, side)
    indptr = np.arange(0, 4 * n + 1, 4, dtype=np.int32)
    indices = neigh.reshape(-1).astype(np.int32).copy()
    degrees = np.full(n, 4, dtype=np.int32)
    return CSRGraph(name=f"lattice_2d_L{side}", n_nodes=n, indptr=indptr, indices=indices, degrees=degrees)


def _ensure_connected(adj: list[set[int]], rng: np.random.Generator) -> None:
    """Reconnect any disconnected components cleanly via edge swaps or bridges if needed."""
    n = len(adj)
    visited = np.zeros(n, dtype=np.bool_)
    comps: list[list[int]] = []
    for start in range(n):
        if visited[start]:
            continue
        comp = []
        q = deque([start])
        visited[start] = True
        while q:
            u = q.popleft()
            comp.append(u)
            for v in adj[u]:
                if not visited[v]:
                    visited[v] = True
                    q.append(v)
        comps.append(comp)
    if len(comps) <= 1:
        return
    comps.sort(key=len, reverse=True)
    main_comp = comps[0]
    for other in comps[1:]:
        u = int(other[int(rng.integers(0, len(other)))])
        v = int(main_comp[int(rng.integers(0, len(main_comp)))])
        adj[u].add(v)
        adj[v].add(u)
        main_comp.extend(other)


def watts_strogatz_2d_csr(side: int, p_rewire: float, seed: int) -> CSRGraph:
    """2D periodic square lattice with undirected edge rewiring probability p_rewire in [0, 1].

    Preserves exact mean degree <k> = 4, avoids self-loops and parallel edges, and ensures
    every node retains degree >= 1 and the graph stays connected.
    """
    if p_rewire <= 0.0:
        return lattice_2d_csr(side)
    n = side * side
    rng = np.random.default_rng(seed)
    neigh = init_neighbor(n, side)
    adj: list[set[int]] = [set(int(x) for x in neigh[i]) for i in range(n)]

    # Canonical undirected edge list (right and down from each site => exactly 2N edges)
    edges = []
    for i in range(n):
        edges.append((i, int(neigh[i, 0])))
        edges.append((i, int(neigh[i, 2])))

    for u, v in edges:
        if rng.random() >= p_rewire:
            continue
        if v not in adj[u] or len(adj[u]) <= 1 or len(adj[v]) <= 1:
            continue
        # Rewire one endpoint u -> w (keeping total edge count = 2N invariant)
        for _ in range(32):
            w = int(rng.integers(0, n))
            if w != u and w != v and w not in adj[u]:
                adj[u].remove(v)
                adj[v].remove(u)
                adj[u].add(w)
                adj[w].add(u)
                break

    _ensure_connected(adj, rng)
    return _adj_sets_to_csr(adj, name=f"ws2d_L{side}_p{p_rewire:g}")


def random_regular_csr(n: int, k: int, seed: int) -> CSRGraph:
    """Deterministic k-regular simple random graph (zero degree heterogeneity, near-zero clustering)."""
    if (n * k) % 2 != 0 or k >= n or k < 2:
        raise ValueError(f"Invalid random regular graph parameters n={n}, k={k}.")
    rng = np.random.default_rng(seed)
    # Start from a circulant k-regular graph (guaranteed simple & connected) and perform
    # 10 * E double-edge swaps (Markov-chain uniform mixing preserving exact degree k).
    adj: list[set[int]] = [set() for _ in range(n)]
    half_k = k // 2
    for i in range(n):
        for step in range(1, half_k + 1):
            j = (i + step) % n
            adj[i].add(j)
            adj[j].add(i)
    if k % 2 == 1:
        half_n = n // 2
        for i in range(half_n):
            j = i + half_n
            adj[i].add(j)
            adj[j].add(i)

    edge_list = [(u, v) for u in range(n) for v in adj[u] if u < v]
    m_edges = len(edge_list)
    n_swaps = 12 * m_edges
    for _ in range(n_swaps):
        idx1 = int(rng.integers(0, m_edges))
        idx2 = int(rng.integers(0, m_edges))
        if idx1 == idx2:
            continue
        u, v = edge_list[idx1]
        x, y = edge_list[idx2]
        if rng.random() < 0.5:
            x, y = y, x
        if u == x or v == y or u == y or v == x:
            continue
        if x in adj[u] or y in adj[v]:
            continue
        # Swap (u,v), (x,y) -> (u,x), (v,y)
        adj[u].remove(v)
        adj[v].remove(u)
        adj[x].remove(y)
        adj[y].remove(x)
        adj[u].add(x)
        adj[x].add(u)
        adj[v].add(y)
        adj[y].add(v)
        edge_list[idx1] = (u, x) if u < x else (x, u)
        edge_list[idx2] = (v, y) if v < y else (y, v)

    _ensure_connected(adj, rng)
    return _adj_sets_to_csr(adj, name=f"rr_N{n}_k{k}")


def barabasi_albert_csr(n: int, m: int, seed: int) -> CSRGraph:
    """Barabasi-Albert scale-free network (m=2 => mean degree ~ 4, power-law P(k) ~ k^-3)."""
    if m < 1 or m >= n:
        raise ValueError(f"Invalid BA parameters n={n}, m={m}.")
    rng = np.random.default_rng(seed)
    m0 = m + 1
    adj: list[set[int]] = [set() for _ in range(n)]
    stubs: list[int] = []
    for u in range(m0):
        for v in range(u + 1, m0):
            adj[u].add(v)
            adj[v].add(u)
            stubs.append(u)
            stubs.append(v)

    for new_node in range(m0, n):
        targets: set[int] = set()
        while len(targets) < m:
            cand = stubs[int(rng.integers(0, len(stubs)))]
            targets.add(cand)
        for t in targets:
            adj[new_node].add(t)
            adj[t].add(new_node)
            stubs.append(new_node)
            stubs.append(t)

    return _adj_sets_to_csr(adj, name=f"ba_N{n}_m{m}")


def erdos_renyi_csr(n: int, mean_k: float, seed: int) -> CSRGraph:
    """Connected Erdos-Renyi G(n, M) random graph with exact mean degree mean_k."""
    rng = np.random.default_rng(seed)
    target_edges = int(round(0.5 * n * mean_k))
    adj: list[set[int]] = [set() for _ in range(n)]
    # Start with a random spanning tree (n-1 edges) to guarantee connectivity without isolated nodes
    order = rng.permutation(n)
    added = 0
    for idx in range(1, n):
        u = int(order[idx])
        v = int(order[int(rng.integers(0, idx))])
        adj[u].add(v)
        adj[v].add(u)
        added += 1
    # Fill remaining edges uniformly at random
    while added < target_edges:
        u = int(rng.integers(0, n))
        v = int(rng.integers(0, n))
        if u != v and v not in adj[u]:
            adj[u].add(v)
            adj[v].add(u)
            added += 1
    return _adj_sets_to_csr(adj, name=f"er_N{n}_k{mean_k:g}")


def graph_stats(graph: CSRGraph, path_samples: int = 64, seed: int = 12345) -> dict[str, float | int | str]:
    """Compute exact degree moments, clustering coefficient, and sampled average shortest path."""
    n = graph.n_nodes
    indptr = graph.indptr
    indices = graph.indices
    deg = graph.degrees.astype(np.float64)

    mean_k = float(deg.mean())
    k_std = float(deg.std())
    het_ratio = float(np.mean(deg * deg) / max(1e-12, mean_k * mean_k))

    # Local clustering coefficient averaged over all nodes
    adj_sets = [set(indices[indptr[i] : indptr[i + 1]].tolist()) for i in range(n)]
    clust_sum = 0.0
    for i in range(n):
        ki = len(adj_sets[i])
        if ki < 2:
            continue
        nbrs = list(adj_sets[i])
        tri = 0
        for a_idx in range(ki):
            u = nbrs[a_idx]
            au = adj_sets[u]
            for b_idx in range(a_idx + 1, ki):
                if nbrs[b_idx] in au:
                    tri += 1
        clust_sum += 2.0 * tri / (ki * (ki - 1))
    clustering = clust_sum / float(n)

    # Sampled BFS average shortest path length
    rng = np.random.default_rng(seed)
    sources = rng.choice(n, size=min(n, path_samples), replace=False)
    dist_sum = 0.0
    pair_count = 0
    for src in sources:
        dist = np.full(n, -1, dtype=np.int32)
        dist[src] = 0
        q = deque([int(src)])
        while q:
            u = q.popleft()
            du = dist[u] + 1
            for idx in range(indptr[u], indptr[u + 1]):
                v = int(indices[idx])
                if dist[v] < 0:
                    dist[v] = du
                    q.append(v)
        valid = dist[dist > 0]
        dist_sum += float(valid.sum())
        pair_count += int(len(valid))
    avg_path = dist_sum / max(1, pair_count)

    return {
        "graph_name": graph.name,
        "n_nodes": int(n),
        "n_edges": int(len(indices) // 2),
        "mean_k": mean_k,
        "k_std": k_std,
        "k_min": int(graph.degrees.min()),
        "k_max": int(graph.degrees.max()),
        "heterogeneity_k2_over_k2bar": het_ratio,
        "clustering": float(clustering),
        "avg_shortest_path": float(avg_path),
    }


@njit
def advance_graph_blocks(
    q: np.ndarray,
    action: np.ndarray,
    state: np.ndarray,
    env: np.ndarray,
    indptr: np.ndarray,
    indices: np.ndarray,
    alpha_arr: np.ndarray,
    gamma_arr: np.ndarray,
    agent_type: np.ndarray,
    group_tag: np.ndarray,
    epsilon: float,
    fermi_k: float,
    theta: float,
    delta: float,
    diffusion: float,
    r_min: float,
    r_max: float,
    cost: float,
    rounds: int,
    block: int = BLOCK,
    degree_scaled_r: bool = False,
) -> np.ndarray:
    """General CSR-network eco-evolutionary PGG kernel with heterogeneous (alpha_i, gamma_i) and Fermi imitators.

    agent_type[i] == 0: independent Q-learner (epsilon-greedy on state s_i, updates Q(s_i, a_i)).
    agent_type[i] == 1: Fermi social imitator (after payoffs, compares with a random neighbor j and
                        adopts a_j with probability 1 / (1 + exp((pi_i - pi_j) / fermi_k)), plus
                        exploration/mutation floor epsilon / 2 matching Q-learners).

    Returns trace of shape (rounds // block, 7):
      [0] fc_all, [1] env_mean, [2] fc_group0, [3] fc_group1, [4] p_s2, [5] switch_rate, [6] greedy_c_q
    """
    n_nodes = len(action)
    threshold = 1.0 / (1.0 + theta)
    r_span = r_max - r_min
    share = np.empty(n_nodes, dtype=np.float64)
    reward = np.empty(n_nodes, dtype=np.float64)
    env_new = np.empty(n_nodes, dtype=np.float64)
    next_action = np.empty(n_nodes, dtype=np.int32)
    inv_group_size = np.empty(n_nodes, dtype=np.float64)
    for i in range(n_nodes):
        inv_group_size[i] = 1.0 / float(indptr[i + 1] - indptr[i] + 1)

    n_g0 = 0
    n_g1 = 0
    n_q = 0
    for i in range(n_nodes):
        if group_tag[i] == 0:
            n_g0 += 1
        else:
            n_g1 += 1
        if agent_type[i] == AGENT_Q_LEARNER:
            n_q += 1

    n_blocks = rounds // block
    trace = np.empty((n_blocks, 7), dtype=np.float64)
    fermi_mut = 0.5 * epsilon
    inv_fermi_k = 1.0 / max(1e-8, fermi_k)

    for b in range(n_blocks):
        coop_total = 0
        coop_g0 = 0
        coop_g1 = 0
        env_total = 0.0
        s2_total = 0
        switch_total = 0
        greedy_q_total = 0

        for _ in range(block):
            # Stage 1: Q-learners choose epsilon-greedy action; Fermi imitators play their current action
            for i in range(n_nodes):
                if agent_type[i] == AGENT_Q_LEARNER:
                    s = state[i]
                    prefers_c = 1 if q[i, s, 1] > q[i, s, 0] else 0
                    greedy_q_total += prefers_c
                    if np.random.random() < epsilon:
                        chosen = np.random.randint(0, 2)
                    else:
                        chosen = prefers_c
                    action[i] = chosen
                else:
                    chosen = action[i]
                coop_total += chosen
                if group_tag[i] == 0:
                    coop_g0 += chosen
                else:
                    coop_g1 += chosen

            # Stage 2a: Group shares and local environment update
            for i in range(n_nodes):
                start = indptr[i]
                stop = indptr[i + 1]
                deg_i = stop - start
                cnt = action[i]
                for ptr in range(start, stop):
                    cnt += action[indices[ptr]]
                local_coop = cnt * inv_group_size[i]
                env_i = env[i]
                r_loc = r_min + r_span * env_i
                if degree_scaled_r:
                    r_loc = r_loc * ((deg_i + 1.0) * 0.2)
                share[i] = r_loc * cost * local_coop

                if diffusion > 0.0 and deg_i > 0:
                    nbr_sum = 0.0
                    for ptr in range(start, stop):
                        nbr_sum += env[indices[ptr]]
                    # Degree-normalized Laplacian matches sum(n_j - n_i) for k=4
                    lap = (nbr_sum - deg_i * env_i) * (4.0 / float(deg_i))
                    n_next = env_i + delta * (local_coop - threshold) + diffusion * lap
                elif delta != 0.0:
                    n_next = env_i + delta * (local_coop - threshold)
                else:
                    n_next = env_i
                if n_next > 1.0:
                    n_next = 1.0
                elif n_next < 0.0:
                    n_next = 0.0
                env_new[i] = n_next

            # Stage 2b: Aggregate payoffs across all (k_i + 1) participating groups
            for i in range(n_nodes):
                start = indptr[i]
                stop = indptr[i + 1]
                gross = share[i]
                for ptr in range(start, stop):
                    gross += share[indices[ptr]]
                reward[i] = gross * inv_group_size[i] - cost * action[i]

            # Stage 3: Synchronous learning (Q-update) & social imitation (Fermi update)
            for i in range(n_nodes):
                s = state[i]
                n_next = env_new[i]
                sn = int(n_next >= 1.0 / 3.0) + int(n_next >= 2.0 / 3.0)
                if sn != s:
                    switch_total += 1
                state[i] = sn
                env[i] = n_next
                if sn == 2:
                    s2_total += 1
                env_total += n_next

                if agent_type[i] == AGENT_Q_LEARNER:
                    a_i = action[i]
                    a_rate = alpha_arr[i]
                    best_next = max(q[i, sn, 0], q[i, sn, 1])
                    q[i, s, a_i] = (1.0 - a_rate) * q[i, s, a_i] + a_rate * (reward[i] + gamma_arr[i] * best_next)
                    next_action[i] = a_i
                else:
                    # Fermi imitation from a random neighbor + mutation floor epsilon / 2
                    start = indptr[i]
                    stop = indptr[i + 1]
                    deg_i = stop - start
                    a_new = action[i]
                    if np.random.random() < fermi_mut:
                        a_new = 1 - a_new
                    elif deg_i > 0:
                        nbr = indices[start + np.random.randint(0, deg_i)]
                        if action[nbr] != a_new:
                            diff = (reward[i] - reward[nbr]) * inv_fermi_k
                            if diff > 40.0:
                                p_adopt = 0.0
                            elif diff < -40.0:
                                p_adopt = 1.0
                            else:
                                p_adopt = 1.0 / (1.0 + math.exp(diff))
                            if np.random.random() < p_adopt:
                                a_new = action[nbr]
                    next_action[i] = a_new

            for i in range(n_nodes):
                if agent_type[i] == AGENT_FERMI_IMITATOR:
                    action[i] = next_action[i]

        denom = float(n_nodes * block)
        trace[b, 0] = coop_total / denom
        trace[b, 1] = env_total / denom
        trace[b, 2] = (coop_g0 / float(n_g0 * block)) if n_g0 > 0 else np.nan
        trace[b, 3] = (coop_g1 / float(n_g1 * block)) if n_g1 > 0 else np.nan
        trace[b, 4] = s2_total / denom
        trace[b, 5] = switch_total / denom
        trace[b, 6] = (greedy_q_total / float(n_q * block)) if n_q > 0 else trace[b, 0]
    return trace


@njit(parallel=True)
def advance_graph_blocks_batch(
    q: np.ndarray,
    actions: np.ndarray,
    states: np.ndarray,
    env: np.ndarray,
    indptrs: np.ndarray,
    indices_flat: np.ndarray,
    edge_offsets: np.ndarray,
    alpha_arrs: np.ndarray,
    gamma_arrs: np.ndarray,
    agent_types: np.ndarray,
    group_tags: np.ndarray,
    epsilons: np.ndarray,
    fermi_ks: np.ndarray,
    thetas: np.ndarray,
    deltas: np.ndarray,
    diffusions: np.ndarray,
    r_mins: np.ndarray,
    r_maxs: np.ndarray,
    degree_scaled_flags: np.ndarray,
    random_seeds: np.ndarray,
    rounds: int,
    block: int = BLOCK,
    cost: float = COST,
) -> np.ndarray:
    """Run heterogeneous-graph / heterogeneous-population trajectories in parallel across threads.

    Each run idx uses graph indptrs[idx] and slice indices_flat[edge_offsets[idx]:edge_offsets[idx+1]],
    allowing distinct random graph realizations per seed inside a single parallel batch!
    """
    n_runs = len(random_seeds)
    traces = np.empty((n_runs, rounds // block, 7), dtype=np.float64)
    for idx in prange(n_runs):
        seed_numba(random_seeds[idx])
        e0 = edge_offsets[idx]
        e1 = edge_offsets[idx + 1]
        traces[idx] = advance_graph_blocks(
            q[idx], actions[idx], states[idx], env[idx],
            indptrs[idx], indices_flat[e0:e1],
            alpha_arrs[idx], gamma_arrs[idx], agent_types[idx], group_tags[idx],
            epsilons[idx], fermi_ks[idx], thetas[idx], deltas[idx], diffusions[idx],
            r_mins[idx], r_maxs[idx], cost, rounds, block, bool(degree_scaled_flags[idx]),
        )
    return traces


def pack_graphs_for_batch(graphs: list[CSRGraph]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack a list of same-N CSRGraph objects into contiguous arrays for advance_graph_blocks_batch."""
    indptrs = np.stack([g.indptr for g in graphs]).astype(np.int32)
    offsets = np.empty(len(graphs) + 1, dtype=np.int64)
    offsets[0] = 0
    for k, g in enumerate(graphs):
        offsets[k + 1] = offsets[k] + len(g.indices)
    indices_flat = np.concatenate([g.indices for g in graphs]).astype(np.int32)
    return indptrs, indices_flat, offsets
