"""Checks of the reduced theory: formulas, equations and the learning rule they are compared with."""

from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "wp3_theory"), str(ROOT / "periodic_theta1")]
from model import (  # noqa: E402
    EDGE, PULL, collapse_time, crossings, frozen, gap_after_recovery, micro, received, reduced,
    rest_level, saddle_node, seed_numba, sliding_cooperation,
)

GAMMA, EPSILON, DT = 0.996, 0.01, 0.1


def homogeneous(value, gap, steps, recovery=0.0, dt=DT):
    fields = np.array([value]), np.array([gap]), np.full(1, 0.55)
    still = np.zeros(1, dtype=bool)
    record = reduced(*fields, 1, 1, GAMMA, EPSILON, recovery, dt, steps, 1, still, 0)[:, 0]
    return record, fields


def test_received_payoff_matches_group_definition():
    rows, cols = 7, 9
    action = np.random.default_rng(1).integers(0, 2, (rows, cols)).astype(float)
    group = sum(np.roll(action, shift, (0, 1)) for shift in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)))
    total = sum(np.roll(8 / 5 * group / 5, shift, (0, 1)) for shift in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)))
    out = np.empty(rows * cols)
    received(action.ravel(), rows, cols, np.empty(rows * cols), out)
    np.testing.assert_allclose(out.reshape(rows, cols) + (EDGE + 0) * action, total - action, atol=1e-12)


def test_learning_rule_matches_the_notebook_at_fixed_environment():
    search = pytest.importorskip("periodic_search")
    side, alpha, rounds = 12, 0.3, 1_500
    neighbors = search.init_neighbor(side * side, side)
    q, action, state, env = search.initial(neighbors, 5)
    q[:, 2] = 1_600 + 5 * q[:, 2]
    env[:], state[:] = 1.0, 2
    q_c, q_d = q[:, 2, 1].copy(), q[:, 2, 0].copy()
    seed_numba(11)
    search.seed_numba(11)
    # delta = 0 freezes the environment at n = 1.
    search.advance(q, action, state, env, neighbors, GAMMA, 1.0, 0.0, 0.0, EPSILON, alpha,
                   4.0, 8.0, 1.0, rounds, np.empty(0, dtype=np.int64))
    seed_numba(11)
    micro(q_c, q_d, side, side, alpha, GAMMA, EPSILON, 1, rounds)
    np.testing.assert_allclose(q_c, q[:, 2, 1], rtol=1e-10)
    np.testing.assert_allclose(q_d, q[:, 2, 0], rtol=1e-10)


def test_sliding_state_balances_the_gap_and_ends_at_the_saddle_node():
    level = np.linspace(saddle_node() + 1e-9, 7, 50)
    f = sliding_cooperation(level)
    np.testing.assert_allclose(f * (level - EDGE - PULL * f), (1 - f) * (level - PULL * f), atol=1e-10)
    assert np.isnan(sliding_cooperation(saddle_node() - 1e-3))
    assert sliding_cooperation(7.0) == pytest.approx(0.546875)   # The trough predicted in WP1.


def test_equations_slide_as_predicted():
    start = rest_level(EPSILON) / (1 - GAMMA)
    steps = int(collapse_time(GAMMA, EPSILON, 6.0) / DT)
    record, (value, gap, mean) = homogeneous(start, 0.0, steps)
    assert gap[0] == 0
    assert value[0] * (1 - GAMMA) == pytest.approx(6.0, abs=0.01)
    assert mean[0] == pytest.approx(float(sliding_cooperation(6.0)), abs=1e-3)
    # Without a recovery level the slide ends at the saddle node.
    record, _ = homogeneous(start, 0.0, 6_000)
    end = np.argmax(record > 0.9) * DT
    assert end == pytest.approx(collapse_time(GAMMA, EPSILON, saddle_node() + 1e-6), rel=0.03)


def test_gap_formula_matches_the_equations():
    start = 6.0
    for age in (50, 200, 800):
        _, (_, gap, _) = homogeneous(start / (1 - GAMMA), 1e-6, int(age / DT) + 1, recovery=6.5)
        assert gap[0] == pytest.approx(gap_after_recovery(age, GAMMA, EPSILON, start), rel=0.02)


def test_uniform_lattice_stays_uniform():
    side = 6
    fields = [np.full(side * side, x) for x in (rest_level(EPSILON) / (1 - GAMMA), 0.0, 0.55)]
    still = np.zeros(side * side, dtype=bool)
    record = reduced(*fields, side, side, GAMMA, EPSILON, 6.0, DT, 300, 10, still, 0)
    alone, _ = homogeneous(rest_level(EPSILON) / (1 - GAMMA), 0.0, 3_000, recovery=6.0)
    np.testing.assert_allclose(record.mean(axis=1), alone.reshape(300, 10).mean(axis=1), atol=1e-5)
    assert np.ptp(record, axis=1).max() < 1e-6


def test_small_learning_rate_follows_the_equations():
    side, alpha = 40, 0.05
    value = np.full(side * side, rest_level(EPSILON) / (1 - GAMMA))
    seed_numba(3)
    record = micro(value, value.copy(), side, side, alpha, GAMMA, EPSILON, 6, 400).mean(axis=1)
    _, (level, _, mean) = homogeneous(rest_level(EPSILON) / (1 - GAMMA), 0.0, int(110 / DT))
    assert record[-1, 1] == pytest.approx(level[0] * (1 - GAMMA), abs=0.02)
    assert record[-1, 0] == pytest.approx(mean[0], abs=0.01)


def test_recovered_regions_advance_only_below_the_threshold():
    for level, advances in ((6.0, True), (6.3, False)):
        sliding, recovered = frozen(24, 80, level, EPSILON, 700, 20, 1)
        assert (recovered[-1] > 1.3 * recovered[50]) == advances
    assert sliding[100:].mean() == pytest.approx(float(sliding_cooperation(6.3)), abs=0.01)


def test_crossings_come_earlier_for_larger_learning_rates():
    span = 1_300
    small, large = (crossings(30, alpha, GAMMA, EPSILON, 6.0, int(span / alpha), 10, int(30 / alpha), 1).cumsum()
                    for alpha in (0.1, 0.5))
    assert large[-1] > small[-1] + 5
