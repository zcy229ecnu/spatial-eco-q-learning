"""Checks of the WP1 kernel against the scan, a brute-force counterfactual and simple fields."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "wp1_mechanism"))
from interventions import (  # noqa: E402
    GAIN, NONE, advance, cooperation_map, cooperative_start, random_start, seed_numba, values,
)
from experiments import intervals, square  # noqa: E402
from scan import DELTA, EPSILON, R_MAX, R_MIN, THETA, advance_fixed  # noqa: E402
from report import collapse_cooperation, critical_probability  # noqa: E402


def test_kernel_matches_scan_bit_for_bit():
    for alpha, gamma, seed in ((0.1, 0.996, 2026), (0.7, 0.1, 2028)):
        expected, neighbors = random_start(20, seed)
        reference = advance_fixed(*expected, neighbors, alpha, gamma, 2_000)
        actual, _ = random_start(20, seed)
        trace = advance(*actual, neighbors, alpha, gamma, 2_000)
        for a, b in zip(actual, expected):
            np.testing.assert_array_equal(a, b)
        np.testing.assert_allclose(trace.reshape(-1, 50).mean(axis=1), reference[:, 0], atol=1e-14)


def outcome(action, env, neighbors):
    """Payoffs, next environment and next state recomputed for the whole lattice."""
    x = (action + action[neighbors].sum(axis=1)) / 5
    share = (R_MIN + (R_MAX - R_MIN) * env) * x
    payoff = (share + share[neighbors].sum(axis=1)) / 5 - action
    env = np.clip(env + DELTA * (x - 1 / (1 + THETA)), 0, 1)
    return payoff, (env >= 1 / 3).astype(int) + (env >= 2 / 3)


def test_counterfactual_update_flips_one_player_at_a_time():
    alpha, gamma = 0.3, 0.9
    fields, neighbors = random_start(12, 5)
    advance(*fields, neighbors, alpha, gamma, 3)  # Keeps environments spread over all three states.
    q, _, state, env = (value.copy() for value in fields)
    advance(*fields, neighbors, alpha, gamma, 1, 1.0)
    action = fields[1].astype(int)
    expected = q.copy()
    for i in range(len(action)):
        for chosen in (0, 1):
            tried = action.copy()
            tried[i] = chosen
            payoff, following = outcome(tried, env, neighbors)
            expected[i, state[i], chosen] = ((1 - alpha) * q[i, state[i], chosen]
                                             + alpha * (payoff[i] + gamma * q[i, following[i]].max()))
    assert len(set(state)) == 3
    np.testing.assert_allclose(fields[0], expected, atol=1e-12)


def test_cooperative_start_is_at_rest():
    gamma = 0.99
    fields, neighbors = cooperative_start(20, 1, gamma)
    advance(*fields, neighbors, 0.05, gamma, 20_000, 1.0)
    cooperate, defect = values(fields[0], fields[2])
    # Three explorers in one group lower n to 0.99 for a round, and the gain with it.
    np.testing.assert_allclose(cooperate - defect, GAIN, atol=1e-3)
    _, start = values(*(cooperative_start(20, 1, gamma)[0][k] for k in (0, 2)))
    assert abs(defect.mean() - start.mean()) < 2


def test_patch_defects_and_shares_random_draws_with_control():
    sites, away = square(4, 48, 48)  # Wraps around both edges of the 50 x 50 lattice.
    assert len(set(sites)) == 16 and (~away).sum() == 14 ** 2
    maps = []
    for patch in (sites, NONE):
        fields, neighbors = cooperative_start(50, 3, 0.996)
        seed_numba(9)
        maps.append(cooperation_map(fields, neighbors, 0.5, 0.996, 3, 0.0, patch))
    assert np.all(maps[0].ravel()[sites] == 0) and maps[1].ravel()[sites].mean() > 0.9
    np.testing.assert_array_equal(maps[0][away], maps[1][away])


def test_intervals_use_hysteresis():
    level = np.array([1, 0.7, 0.8, 0.7, 0.95, 1, 0.6, 0.95])[:, None]
    _, on, off = next(intervals(level < 0.75, level > 0.9))
    assert on.tolist() == [1, 6] and off.tolist() == [4, 7]


def test_drift_balance():
    assert abs(collapse_cooperation(0.0) - 0.547) < 1e-3
    limit = critical_probability()
    assert abs(limit - 0.523) < 1e-3
    assert np.isnan(collapse_cooperation(limit + 1e-3)) and collapse_cooperation(limit - 1e-6) < 0.78
    assert EPSILON == 0.01 and R_MAX == 8
