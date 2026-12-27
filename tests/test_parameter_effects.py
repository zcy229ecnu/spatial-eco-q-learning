"""Checks of parameter_effects: the kernel against the notebook, exact symmetries, and the
regime measures on synthetic fields."""

from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "parameter_effects"), str(ROOT / "periodic_theta1")]

from measure import describe  # noqa: E402
from model import BLOCK, PATCH, Parameters, replace, start  # noqa: E402
from periodic_search import advance as notebook, init_neighbor, initial, seed_numba  # noqa: E402

CASES = [
    Parameters(epsilon=0.0),
    Parameters(alpha=0.5, theta=0.35, delta=0.3, D=0.07, r_min=2.0, r_max=5.2, c=1.7, epsilon=0.0),
    Parameters(alpha=0.5, gamma=0.9, theta=0.6, delta=1.0, r_max=5.0, L=36, epsilon=0.0),
]


def run_notebook(p, seed, rounds):
    neighbors = init_neighbor(p.L ** 2, p.L)
    q, action, state, env = initial(neighbors, seed)
    seed_numba(seed)
    series = notebook(q, action, state, env, neighbors, p.gamma, p.theta, p.delta, p.D, p.epsilon,
                      p.alpha, p.r_min, p.r_max, p.c, rounds, np.empty(0, dtype=np.int64))
    return q, env, series


def table(lattice):
    return lattice.view(lattice.q).transpose(1, 2, 0).reshape(-1, 3, 2)


@pytest.mark.parametrize("p", CASES)
def test_matches_notebook_bit_for_bit_without_exploration(p):
    q, env, (cooperation, state0, state2, environment, *_) = run_notebook(p, 7, 2_000)
    lattice = start(p, 7)
    trace, _, _ = lattice.advance(2_000 // BLOCK)
    np.testing.assert_array_equal(table(lattice), q)
    np.testing.assert_array_equal(lattice.view(lattice.env).ravel(), env)
    for column, series in enumerate((cooperation, environment, state0, state2)):
        np.testing.assert_allclose(trace[:, column], series.reshape(-1, BLOCK).mean(axis=1), atol=1e-12)


def test_matches_notebook_statistically_with_exploration():
    """Stationary point with an active environment: means over seeds agree within their error."""
    p = Parameters(alpha=0.5, gamma=0.5, epsilon=0.05, theta=0.4)
    ours, theirs = [], []
    for seed in range(6):
        trace, _, _ = start(p, seed).advance(400)
        ours.append(trace[200:, :2].mean(axis=0))
        _, _, series = run_notebook(p, 100 + seed, 20_000)
        theirs.append((series[0][10_000:].mean(), series[3][10_000:].mean()))
    ours, theirs = np.array(ours), np.array(theirs)
    error = np.sqrt((ours.var(axis=0, ddof=1) + theirs.var(axis=0, ddof=1)) / 6)
    assert (np.abs(ours.mean(axis=0) - theirs.mean(axis=0)) < 4 * error + 1e-4).all()


def test_cost_only_sets_the_unit_of_q():
    """Multiplying c and the initial Q table by a power of two leaves every action unchanged."""
    p = Parameters(alpha=0.5, theta=0.6)
    one, four = start(p, 3), start(replace(p, c=4.0), 3)
    four.q *= 4.0
    a, b = one.advance(200)[0], four.advance(200)[0]
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(4.0 * one.q, four.q)


def test_initial_actions_are_never_read():
    neighbors = init_neighbor(400, 20)
    results = []
    for fill in (0, 1):
        q, action, state, env = initial(neighbors, 1)
        action[:] = fill
        seed_numba(1)
        notebook(q, action, state, env, neighbors, 0.9, 1.0, 0.1, 0.0, 0.01, 0.1, 4.0, 8.0, 1.0,
                 500, np.empty(0, dtype=np.int64))
        results.append(q)
    np.testing.assert_array_equal(*results)


def wave_field(kind, side=48, period=40, frames=1600):
    t = np.arange(frames)[:, None, None]
    y, x = np.meshgrid(np.arange(side), np.arange(side), indexing="ij")
    if kind == "sync":
        phase = np.zeros((side, side))
    elif kind == "plane":
        phase = 2 * np.pi * 2 * x / side
    else:  # a +1/-1 pair of cores in a periodic box
        z = lambda cx, cy: np.sin(np.pi * (x - cx) / side) + 1j * np.sin(np.pi * (y - cy) / side)
        phase = np.angle(z(12.3, 24.4)) - np.angle(z(36.3, 24.4))
    rng = np.random.default_rng(0)
    mean = 0.8 + 0.18 * np.cos(2 * np.pi * t / period - phase)
    return rng.binomial(PATCH ** 2 * BLOCK, mean).astype(np.uint8)


@pytest.mark.parametrize("kind, regime", [("sync", "synchronous"), ("plane", "plane"), ("spiral", "spiral")])
def test_regimes_of_synthetic_fields(kind, regime):
    patches = wave_field(kind)
    trace = np.zeros((len(patches), 5))
    trace[:, 0] = patches.mean(axis=(1, 2)) / (PATCH ** 2 * BLOCK)
    row, _ = describe(trace, patches)
    assert row["regime"] == regime
    assert row["period"] == pytest.approx(40 * BLOCK, rel=0.01)
    if kind == "plane":
        assert row["wavelength"] == pytest.approx(48, rel=0.02)


def test_exploration_noise_is_stationary():
    patches = np.random.default_rng(1).binomial(PATCH ** 2 * BLOCK, 0.75, (900, 25, 25)).astype(np.uint8)
    trace = np.zeros((900, 5))
    trace[:, 0] = patches.mean(axis=(1, 2)) / (PATCH ** 2 * BLOCK)
    assert describe(trace, patches)[0]["regime"] == "stationary"


def test_published_oscillation_is_reproduced():
    """alpha = 0.5, gamma = 0.996, L = 50: period 2,750 rounds and mean 90.86% in the README."""
    trace, patches, _ = start(Parameters(alpha=0.5), 2026).advance(12_000)
    row, _ = describe(trace, patches)
    assert row["regime"] == "synchronous"
    assert row["cooperation_mean"] == pytest.approx(0.9086, abs=0.003)
    assert row["median_gap_rounds"] == pytest.approx(2_750, rel=0.05)
