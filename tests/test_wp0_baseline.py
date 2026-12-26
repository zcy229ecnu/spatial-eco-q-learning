"""Checks of the WP0 kernel and of the regime labels on fields with known structure."""

from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "wp0_baseline"))
from engine import BLOCK, DELTA, PATCH, advance, init_neighbor, start  # noqa: E402
from regimes import describe  # noqa: E402
from scan import advance_fixed, seed_numba  # noqa: E402


@pytest.mark.parametrize("side,alpha,gamma,seed", [(50, 0.1, 0.996, 2026), (50, 0.7, 0.1, 2028), (36, 1.0, 0.5, 7)])
def test_kernel_matches_scan_bit_for_bit(side, alpha, gamma, seed):
    ours = start(side, seed)
    theirs = tuple(value.copy() for value in ours)
    trace, maps = advance(*ours, side, alpha, gamma, DELTA, 3_000, seed + 50_000, True)
    seed_numba(seed + 50_000)
    expected = advance_fixed(*theirs, init_neighbor(side * side, side), alpha, gamma, 3_000)
    for actual, wanted in zip(ours, theirs):
        np.testing.assert_array_equal(actual, wanted)
    np.testing.assert_allclose(trace, expected, rtol=0, atol=1e-12)
    np.testing.assert_allclose(maps.mean(axis=(1, 2)) / (PATCH**2 * BLOCK), trace[:, 0], atol=1e-12)


def test_fixed_environment_stays_healthy_and_shares_the_start():
    dynamic, fixed = start(20, 3), start(20, 3, fixed_environment=True)
    np.testing.assert_array_equal(dynamic[0], fixed[0])
    np.testing.assert_array_equal(dynamic[1], fixed[1])
    trace, _ = advance(*fixed, 20, 0.5, 0.996, 0.0, 2_000, 1, False)
    np.testing.assert_array_equal(fixed[3], 1.0)
    np.testing.assert_allclose(trace[:, 1], 1.0, atol=1e-12)


def describe_phase(phase_map, blocks=2_700, period=50, noise=0.0):
    """Build counts from a local oscillator with the given spatial phase offsets."""
    time = 2 * np.pi * np.arange(blocks) / period
    level = 0.8 + 0.15 * np.cos(time[:, None, None] - phase_map)
    level += noise * np.random.default_rng(0).standard_normal(level.shape)
    counts = np.rint(np.clip(level, 0, 1) * PATCH**2 * BLOCK).astype(np.uint8)
    trace = np.column_stack([counts.mean(axis=(1, 2)) / (PATCH**2 * BLOCK), np.ones(blocks)])
    return describe(trace, counts)


def test_labels_on_constructed_fields():
    rows, columns = np.mgrid[:25, :25]
    flat = describe_phase(np.zeros((25, 25)), noise=0.01)
    assert (flat["regime"], flat["subtype"]) == ("synchronous", "periodic")
    assert flat["local_period_rounds"] == 2_500

    plane = describe_phase(2 * np.pi * columns / 25)
    assert (plane["regime"], plane["subtype"]) == ("wave", "plane")
    assert plane["defects_median"] == 0 and plane["synchrony"] < 0.05

    # Two opposite pairs of cores, as periodic boundaries require a total charge of zero.
    x, y = 2 * np.pi * (columns + 0.5) / 25, 2 * np.pi * (rows + 0.5) / 25
    spiral = describe_phase(np.angle(np.sin(x) + 1j * np.sin(y)))
    assert (spiral["regime"], spiral["subtype"]) == ("wave", "spiral")
    assert spiral["defects_median"] == 4


def test_labels_without_a_cycle():
    random = np.random.default_rng(1)
    quiet = random.binomial(200, 0.995, (2_700, 25, 25)).astype(np.uint8)
    noisy = random.binomial(200, random.uniform(0.6, 1.0, (2_700, 25, 25))).astype(np.uint8)
    for counts, regime in ((quiet, "stationary"), (noisy, "irregular")):
        trace = np.column_stack([counts.mean(axis=(1, 2)) / 200, np.ones(len(counts))])
        assert describe(trace, counts)["regime"] == regime


def test_change_of_state_is_reported_as_switching():
    columns = np.arange(25)[None, None, :]
    time = 2 * np.pi * np.arange(2_700)[:, None, None] / 50
    offset = np.where(np.arange(2_700)[:, None, None] < 1_500, 2 * np.pi * columns / 25, 0.0)
    level = np.broadcast_to(0.8 + 0.15 * np.cos(time - offset), (2_700, 25, 25))
    counts = np.rint(level * 200).astype(np.uint8)
    trace = np.column_stack([counts.mean(axis=(1, 2)) / 200, np.ones(2_700)])
    assert describe(trace, counts)["regime"] == "switching"
