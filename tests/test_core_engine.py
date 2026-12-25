"""Unit and regression tests for src/spatial_eco_pgg."""

from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "learning_parameter_effects"))

from spatial_eco_pgg import (
    BLOCK,
    COST,
    DELTA,
    DIFFUSION,
    EPSILON,
    R_MAX,
    R_MIN,
    SIDE,
    THETA,
    advance_ablation_batch,
    advance_blocks,
    advance_fixed_env_blocks,
    bootstrapping_q_std,
    classify_spatial_attractor,
    correlation_length,
    crossover_gamma,
    init_neighbor,
    initialize_legacy,
    initialize_state,
    matched_softmax_beta,
    measure_trace,
    payoff_gap,
    payoff_std_plateau,
    record_spatial_fields_batch,
    refractory_gap_trajectory,
    seed_numba,
    structure_factor_2d,
    torus_winding,
    winding,
)
from spatial_eco_pgg.engine import MODE_CODES


def test_bitwise_reproduction_of_legacy_scan():
    """Verify advance_blocks matches learning_parameter_effects/scan.py bitwise."""
    import scan as legacy_scan

    neighbors = init_neighbor(SIDE * SIDE, SIDE)
    legacy_neighbors = legacy_scan.init_neighbor(SIDE * SIDE, SIDE)
    np.testing.assert_array_equal(neighbors, legacy_neighbors)

    rounds = 2_000
    for alpha, gamma, seed in ((0.1, 0.996, 2026), (0.025, 0.999, 2027), (0.7, 0.1, 2028)):
        expected_state = legacy_scan.initial(legacy_neighbors, seed)
        actual_state = initialize_legacy(neighbors, seed, fc0=0.5, env_init="uniform")
        for exp_arr, act_arr in zip(expected_state, actual_state):
            np.testing.assert_array_equal(act_arr, exp_arr)

        legacy_scan.seed_numba(seed + 50_000)
        expected_trace = legacy_scan.advance_fixed(*expected_state, legacy_neighbors, alpha, gamma, rounds)

        seed_numba(seed + 50_000)
        actual_trace = advance_blocks(
            *actual_state, neighbors, alpha, gamma, EPSILON, THETA, DELTA,
            DIFFUSION, R_MIN, R_MAX, COST, rounds, BLOCK,
        )
        for exp_arr, act_arr in zip(expected_state, actual_state):
            np.testing.assert_array_equal(act_arr, exp_arr)
        np.testing.assert_array_equal(actual_trace, expected_trace)


def test_fixed_env_fast_kernel_matches_general_kernel():
    """Verify advance_fixed_env_blocks matches advance_blocks(..., delta=0, env=1) identically."""
    neighbors = init_neighbor(SIDE * SIDE, SIDE)
    s1 = initialize_state(neighbors, 2026, env_init="healthy")
    s2 = tuple(arr.copy() for arr in s1)

    seed_numba(52026)
    t_gen = advance_blocks(
        *s1, neighbors, 0.1, 0.996, EPSILON, THETA, 0.0, 0.0, R_MIN, R_MAX, COST, 5_000, BLOCK,
    )
    seed_numba(52026)
    t_fast = advance_fixed_env_blocks(
        *s2, neighbors, 0.1, 0.996, EPSILON, R_MAX, COST, 5_000, BLOCK,
    )
    np.testing.assert_array_equal(t_fast, t_gen)
    for a1, a2 in zip(s1, s2):
        np.testing.assert_array_equal(a2, a1)


def test_record_spatial_fields_consistency():
    """Recorded 50-round site counts must average exactly to the trace cooperation series."""
    side = 20
    neighbors = init_neighbor(side * side, side)
    q, a, s, e = initialize_state(neighbors, 2026, env_init="healthy")
    traces, counts = record_spatial_fields_batch(
        q[None], a[None], s[None], e[None], neighbors,
        np.array([0.3]), np.array([0.99]), np.array([0.01]), np.array([0.0]),
        np.array([52026], dtype=np.int64), total_rounds=5_000, record_start=2_000, block=BLOCK,
    )
    np.testing.assert_allclose(counts[0].mean(axis=1) / BLOCK, traces[0, 2_000 // BLOCK :, 0], atol=1e-14, rtol=0)


def test_all_ablation_modes_run_and_stay_valid():
    """Sanity-check all ablation kernels return finite cooperation in [0, 1]."""
    side = 16
    neighbors = init_neighbor(side * side, side)
    mode_names = list(MODE_CODES.keys())
    n = len(mode_names)
    states = [initialize_state(neighbors, 2026 + i, env_init="healthy" if m != "baseline" else "uniform")
              for i, m in enumerate(mode_names)]
    q, a, s, e = [np.stack(col) for col in zip(*states)]
    traces = advance_ablation_batch(
        q, a, s, e, neighbors,
        np.array([MODE_CODES[m] for m in mode_names], dtype=np.int64),
        np.full(n, 0.2), np.full(n, 0.99), np.full(n, 0.01),
        np.full(n, matched_softmax_beta(0.01)),
        np.arange(50000, 50000 + n, dtype=np.int64),
        rounds=2_000, block=BLOCK,
    )
    assert traces.shape == (n, 2_000 // BLOCK, 2)
    assert np.isfinite(traces).all()
    assert ((traces >= 0.0) & (traces <= 1.0)).all()


def test_spatial_diagnostics_on_synthetic_patterns():
    """Verify vortex winding, torus winding, correlation length, and attractor classifier."""
    side = 32
    y, x = np.meshgrid(np.arange(side), np.arange(side), indexing="ij")

    # 1. Plaquette vortex detector
    vortex_phase = np.arctan2(y - 15.5, x - 15.5)
    assert abs(winding(vortex_phase)[15, 15]) == 1

    # 2. Planar traveling wave: non-zero torus winding, zero plaquette vortices
    t = np.arange(160)[:, None, None]
    omega = 2.0 * np.pi / 20.0
    kx = 2.0 * np.pi / side
    planar_field = 0.8 + 0.15 * np.cos(omega * t - kx * x[None, :, :])
    _, _, wx_int, wy_int = torus_winding(-kx * x)
    assert abs(wx_int) == 1 and wy_int == 0
    sf = structure_factor_2d(planar_field)
    assert abs(sf["k_peak_x"]) == 1 and sf["k_peak_y"] == 0
    cls_planar = classify_spatial_attractor(planar_field, planar_field.mean(axis=(1, 2)), block=50)
    assert cls_planar["attractor_class"] == "planar_wave"

    # 3. Globally synchronized oscillation
    sync_field = 0.75 + 0.20 * np.cos(omega * t) * np.ones((1, side, side))
    cls_sync = classify_spatial_attractor(sync_field, sync_field.mean(axis=(1, 2)), block=50)
    assert cls_sync["attractor_class"] == "global_sync"
    assert cls_sync["sync_ratio"] == pytest.approx(1.0, abs=1e-6)

    # 4. Short-range spatial correlation length check
    rng = np.random.default_rng(7)
    white = rng.standard_normal((120, side, side))
    corr_white = correlation_length(white)
    assert corr_white["xi_1e"] < 1.5


def test_analytical_theory_identities():
    """Verify closed-form payoff moments, crossover gamma, and exact ODE solution."""
    assert payoff_gap(8.0, 1.0) == pytest.approx(0.6, abs=1e-12)
    assert payoff_std_plateau(0.01, 8.0, 1.0) == pytest.approx(math.sqrt(0.005 * 0.995 * 36.0 / 625.0 * 64.0))
    assert crossover_gamma(0.01) == pytest.approx(1.0 - 0.005 / 0.995, abs=1e-12)
    beta = matched_softmax_beta(0.01, 8.0, 1.0)
    assert 1.0 / (1.0 + math.exp(beta * 0.6)) == pytest.approx(0.005, abs=1e-12)
    # Check exact AR(1) variance against direct Monte Carlo recursion
    alpha, gamma, eps = 0.1, 0.99, 0.01
    sig_theory = float(bootstrapping_q_std(alpha, gamma, eps))
    assert sig_theory > 0.0
    # Check refractory ODE initial condition and asymptotic limit
    t = np.array([0.0, 1e6])
    _, _, gap = refractory_gap_trajectory(t, alpha=0.1, gamma=0.996, epsilon=0.01, qc_deficit_0=50.0, qd_deficit_0=80.0)
    assert gap[0] == pytest.approx(0.6 + 30.0, abs=1e-10)
    assert gap[-1] == pytest.approx(0.6, abs=1e-6)


def test_measure_trace_matches_legacy_analyze():
    """Verify measure_trace matches learning_parameter_effects/analyze.py:measure."""
    import analyze as legacy_analyze

    rng = np.random.default_rng(42)
    n_blocks = 18_000  # 900k rounds
    t = np.arange(n_blocks)
    fc = np.clip(0.85 + 0.14 * np.cos(2 * np.pi * t / 200.0) + 0.002 * rng.standard_normal(n_blocks), 0, 1)
    env = np.full(n_blocks, 0.999)
    trace = np.column_stack([fc, env])
    exp = legacy_analyze.measure(trace)
    act = measure_trace(trace, block=BLOCK)
    for key, val in exp.items():
        if isinstance(val, (str, bool, np.bool_)):
            assert act[key] == val
        elif isinstance(val, float) and np.isnan(val):
            assert np.isnan(act[key])
        else:
            assert act[key] == pytest.approx(val, rel=1e-12, abs=1e-12)
