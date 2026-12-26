"""Unit tests for P1 eco-coupling engine extensions: telemetry, diffusion, Weitz feedback, counterfactuals."""

from __future__ import annotations

import numpy as np
import pytest

from spatial_eco_pgg import (
    BLOCK,
    advance_ablation_batch,
    advance_blocks,
    advance_eco_blocks,
    advance_eco_blocks_batch,
    advance_global_pool_eco,
    init_neighbor,
    initialize_legacy,
    initialize_regime_state,
    measure_eco_trace,
    record_eco_fields_batch,
    seed_numba,
)


def test_eco_kernel_matches_advance_blocks_bitwise():
    """advance_eco_blocks must reproduce advance_blocks bitwise on fc and env."""
    side = 16
    neigh = init_neighbor(side * side, side)
    q1, a1, s1, n1 = initialize_legacy(neigh, 2026)
    q2, a2, s2, n2 = q1.copy(), a1.copy(), s1.copy(), n1.copy()

    seed_numba(777)
    tr_base = advance_blocks(
        q1, a1, s1, n1, neigh, 0.1, 0.9, 0.01, 0.6, 0.1, 0.05, 4.0, 8.0, 1.0, 1000, 50
    )
    seed_numba(777)
    tr_eco, occ = advance_eco_blocks(
        q2, a2, s2, n2, neigh, 0.1, 0.9, 0.01, 0.6, 0.1, 0.05, 4.0, 8.0, 1.0, 1000, 50,
        False, False, 500,
    )

    np.testing.assert_array_equal(tr_eco[:, :2], tr_base)
    np.testing.assert_array_equal(q2, q1)
    np.testing.assert_array_equal(n2, n1)
    np.testing.assert_array_equal(s2, s1)
    # State probabilities sum to 1 everywhere
    np.testing.assert_allclose(tr_eco[:, 2] + tr_eco[:, 3] + tr_eco[:, 4], 1.0, atol=1e-12)
    assert np.all((tr_eco[:, 5] >= 0.0) & (tr_eco[:, 5] <= 1.0))
    assert np.all((tr_eco[:, 6] >= 0.0) & (tr_eco[:, 6] <= 1.0))
    assert np.all((occ >= 0) & (occ <= 500))


def test_eco_counterfactual_matches_p0_fixed_env():
    """With delta=0, D=0, n=1, counterfactual eco kernel matches P0 counterfactual ablation."""
    side = 12
    neigh = init_neighbor(side * side, side)
    q1, a1, s1, n1 = initialize_legacy(neigh, 2027, env_init="healthy")
    q2, a2, s2, n2 = q1.copy(), a1.copy(), s1.copy(), n1.copy()

    tr_p0 = advance_ablation_batch(
        q1[None], a1[None], s1[None], n1[None], neigh,
        np.array([2], dtype=np.int32),  # MODE_COUNTERFACTUAL
        np.array([0.1]), np.array([0.99]), np.array([0.01]), np.array([0.0]),
        np.array([999], dtype=np.int64), 1000, 50,
    )[0]
    tr_eco, _ = advance_eco_blocks_batch(
        q2[None], a2[None], s2[None], n2[None], neigh,
        np.array([0.1]), np.array([0.99]), np.array([0.01]),
        np.array([1.0]), np.array([0.0]), np.array([0.0]),
        np.array([4.0]), np.array([8.0]),
        np.array([False]), np.array([True]),
        np.array([999], dtype=np.int64), 1000, 50, 1.0, 500,
    )
    np.testing.assert_allclose(tr_eco[0, :, :2], tr_p0, rtol=1e-12, atol=1e-12)


def test_diffusion_conserves_mean_and_smooths_step():
    """With delta=0 and interior env values, diffusion D > 0 conserves mean and reduces variance."""
    side = 16
    neigh = init_neighbor(side * side, side)
    q, a, s, n = initialize_regime_state(neigh, 2026, mode="random")
    # Interior step function away from [0, 1] clipping bounds
    sites = np.arange(side * side)
    n[:] = np.where((sites % side) < side // 2, 0.25, 0.75)
    s[:] = (n >= 1.0 / 3.0).astype(np.int32) + (n >= 2.0 / 3.0).astype(np.int32)
    initial_mean = float(n.mean())
    initial_var = float(n.var())

    seed_numba(123)
    advance_eco_blocks(
        q, a, s, n, neigh, 0.1, 0.5, 0.01, 1.0, 0.0, 0.1, 4.0, 8.0, 1.0, 200, 50,
        False, False, 0,
    )
    assert float(n.mean()) == pytest.approx(initial_mean, abs=1e-12)
    assert float(n.var()) < 0.05 * initial_var


def test_weitz_reverse_feedback_direction():
    """In Weitz reverse feedback, healthy n=1 gives r=r_min<5 (favors D) while n=0 gives r=r_max>5 (favors C)."""
    side = 12
    neigh = init_neighbor(side * side, side)
    # Lock n=1, delta=0, reverse_feedback=True with r_min=2.0, r_max=8.0 -> r_eff=2.0 (<5 -> defection!)
    q1, a1, s1, n1 = initialize_legacy(neigh, 2026, env_init="healthy")
    seed_numba(101)
    tr_high_n, _ = advance_eco_blocks(
        q1, a1, s1, n1, neigh, 0.2, 0.0, 0.01, 1.0, 0.0, 0.0, 2.0, 8.0, 1.0, 5000, 50,
        True, True, 2500,
    )
    # Lock n=0, delta=0, reverse_feedback=True with r_min=2.0, r_max=8.0 -> r_eff=8.0 (>5 -> cooperation!)
    q0, a0, s0, n0 = initialize_legacy(neigh, 2026, env_init="uniform")
    n0[:] = 0.0
    s0[:] = 0
    seed_numba(101)
    tr_low_n, _ = advance_eco_blocks(
        q0, a0, s0, n0, neigh, 0.2, 0.0, 0.01, 1.0, 0.0, 0.0, 2.0, 8.0, 1.0, 5000, 50,
        True, True, 2500,
    )
    assert tr_high_n[-10:, 0].mean() < 0.05
    assert tr_low_n[-10:, 0].mean() > 0.95


def test_regime_initializers_and_field_recorder():
    """All 4 initializers work and record_eco_fields_batch matches advance_eco_blocks_batch."""
    side = 10
    neigh = init_neighbor(side * side, side)
    modes = ["random", "low", "high", "stripe"]
    inits = [initialize_regime_state(neigh, 2026, mode=m, r_max=4.8, gamma=0.9) for m in modes]

    # Verify boundary invariants
    _, a_low, s_low, n_low = inits[1]
    assert np.all(a_low == 0) and np.all(s_low == 0) and np.all(n_low == 0.0)
    _, a_hi, s_hi, n_hi = inits[2]
    assert np.all(a_hi == 1) and np.all(s_hi == 2) and np.all(n_hi == 1.0)
    _, a_st, s_st, n_st = inits[3]
    assert a_st.mean() == pytest.approx(0.5)
    assert n_st.mean() == pytest.approx(0.5)

    q_arr = np.stack([x[0] for x in inits])
    a_arr = np.stack([x[1] for x in inits])
    s_arr = np.stack([x[2] for x in inits])
    n_arr = np.stack([x[3] for x in inits])

    n_runs = len(modes)
    tr_rec, counts, env_f, occ = record_eco_fields_batch(
        q_arr.copy(), a_arr.copy(), s_arr.copy(), n_arr.copy(), neigh,
        np.full(n_runs, 0.1), np.full(n_runs, 0.9), np.full(n_runs, 0.01),
        np.full(n_runs, 0.8), np.full(n_runs, 0.1), np.full(n_runs, 0.05),
        np.full(n_runs, 4.0), np.full(n_runs, 4.8),
        np.zeros(n_runs, dtype=np.bool_), np.zeros(n_runs, dtype=np.bool_),
        np.full(n_runs, 42, dtype=np.int64),
        total_rounds=900, record_start=450, block=BLOCK,
    )
    tr_batch, occ_batch = advance_eco_blocks_batch(
        q_arr.copy(), a_arr.copy(), s_arr.copy(), n_arr.copy(), neigh,
        np.full(n_runs, 0.1), np.full(n_runs, 0.9), np.full(n_runs, 0.01),
        np.full(n_runs, 0.8), np.full(n_runs, 0.1), np.full(n_runs, 0.05),
        np.full(n_runs, 4.0), np.full(n_runs, 4.8),
        np.zeros(n_runs, dtype=np.bool_), np.zeros(n_runs, dtype=np.bool_),
        np.full(n_runs, 42, dtype=np.int64),
        rounds=900, block=BLOCK, cost=1.0, tail_start=450,
    )
    np.testing.assert_array_equal(tr_rec, tr_batch)
    np.testing.assert_array_equal(occ, occ_batch)
    # Recorded spatial averages must match trace columns 0 and 1
    rec_start_b = 450 // BLOCK
    np.testing.assert_allclose(counts.mean(axis=2) / BLOCK, tr_rec[:, rec_start_b:, 0], atol=1e-12)
    np.testing.assert_allclose(env_f.mean(axis=2), tr_rec[:, rec_start_b:, 1], atol=1e-6)

    m = measure_eco_trace(tr_rec[0], greedy_occ=occ[0], tail_rounds=450, block=BLOCK)
    assert "env_span" in m and "switch_rate_mean" in m and "fraction_mostly_c" in m
    assert m["p_s0_mean"] + m["p_s1_mean"] + m["p_s2_mean"] == pytest.approx(1.0, abs=1e-12)


def test_global_pool_weitz_counterfactual_oscillates_at_gamma_zero():
    """Global-pool Weitz reverse feedback drives large limit cycles even at gamma=0 with counterfactual Q."""
    side = 12
    neigh = init_neighbor(side * side, side)
    q, a, _, _ = initialize_regime_state(neigh, 2026, mode="random", r_min=2.0, r_max=8.0, gamma=0.0, reverse_feedback=True)
    seed_numba(2026)
    tr = advance_global_pool_eco(
        q, a, neigh, 0.1, 0.0, 0.01, 1.0, 0.05, 2.0, 8.0, 1.0, 4000, True, True, 0.5
    )
    late = tr[1000:]
    fc_span = float(np.quantile(late[:, 0], 0.95) - np.quantile(late[:, 0], 0.05))
    env_span = float(np.quantile(late[:, 1], 0.95) - np.quantile(late[:, 1], 0.05))
    np.testing.assert_allclose(late[:, 2] + late[:, 3] + late[:, 4], 1.0, atol=1e-12)
    assert fc_span > 0.5
    assert env_span > 0.15
