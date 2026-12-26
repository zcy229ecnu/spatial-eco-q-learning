"""Checks of the WP2 kernel and of the wave measurements on fields with known answers."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "wp2_waves"))
from kernel import (  # noqa: E402
    DELTA, EPSILON, R_MAX, R_MIN, THETA, advance, init_neighbor, random_start, seed_numba,
)
from measure import (  # noqa: E402
    analytic_signal, core_charges, front_speeds, link, local_period, smooth, synchrony,
    torus_winding, wavelength,
)
from wave_experiments import describe_windows, shorten  # noqa: E402
from wave_report import lifetimes, logistic_midpoint, spiral_end  # noqa: E402
from scan import COST, reference_advance  # noqa: E402
from track_candidates import tracks  # noqa: E402


def test_kernel_matches_reference_bit_for_bit_without_exploration():
    side = 30
    neighbors = init_neighbor(side * side, side)
    for alpha, gamma, seed in ((0.1, 0.996, 2026), (0.7, 0.1, 2028), (0.5, 0.9, 5)):
        q, action, state, env = random_start(side, seed)
        expected = (np.ascontiguousarray(np.moveaxis(q, 2, 0)), action.astype(np.int64),
                    state.copy(), env.copy())
        seen = set()
        for rounds in (1, 2, 7, 40, 150):
            reference_advance(*expected, neighbors, gamma, THETA, DELTA, 0.0, 0.0, alpha,
                              R_MIN, R_MAX, COST, rounds, np.empty(0, dtype=np.int64))
            advance(q, action, state, env, side, alpha, gamma, 0.0, 1, rounds)
            np.testing.assert_array_equal(np.moveaxis(q, 2, 0), expected[0])
            for actual, reference in zip((action, state, env), expected[1:]):
                np.testing.assert_array_equal(actual, reference)
            seen |= set(state)
        assert seen == {0, 1, 2}


def test_exploration_has_the_right_rate_and_no_spatial_bias():
    side, epsilon, rounds = 40, 0.04, 20_000
    _, action, state, env = random_start(side, 1)
    q = np.zeros((3, 2, side * side))
    q[:, 1] = 1e9  # Cooperation is always greedy, so every defection is an exploration.
    state[:], env[:] = 2, 1.0
    seed_numba(3)
    counts = advance(q, action, state, env, side, 1e-12, 0.0, epsilon, 1, rounds)[0]
    defections = rounds - counts.astype(float)
    expected = rounds * epsilon / 2
    assert abs(defections.mean() / expected - 1) < 4 / np.sqrt(expected * side * side)
    assert 0.9 < defections.var() / (expected * (1 - epsilon / 2)) < 1.1


def test_held_sites_defect():
    side = 20
    held = np.array([0, 21, 399])
    fields = random_start(side, 1)
    counts = advance(*fields, side, 0.5, 0.9, EPSILON, 1, 30, held)[0].ravel()
    assert (counts[held] == 0).all() and counts.sum() > 0


def travelling(frames, side, period, length):
    """A plane wave whose cooperation drops for a quarter of each period."""
    t, _, x = np.meshgrid(np.arange(frames), np.arange(side), np.arange(side), indexing="ij")
    phase = (t / period - x / length) % 1
    return (1 - 0.4 * (phase < 0.25)).astype(np.float32)


def test_plane_wave_measurements():
    period, length = 40, 25
    field = smooth(travelling(400, 50, period, length), 1.0)
    lag, _ = local_period(field)
    assert abs(lag - period) < 0.5 and synchrony(field) < 0.05
    signal = analytic_signal(field, lag)
    assert abs(wavelength(signal) - length) < 0.5
    assert abs(torus_winding(signal)) == 2
    assert not core_charges(signal)[0].any()
    speeds = front_speeds(field[:200], lag)
    assert abs(np.median(speeds) - length / period) < 0.02


def test_spiral_pair_is_found_only_without_the_amplitude_rule():
    side, period = 60, 40
    y, x = np.meshgrid(np.arange(side), np.arange(side), indexing="ij")
    ahead = np.hypot(y - 29.5, x - 14.5), np.arctan2(y - 29.5, x - 14.5)
    behind = np.hypot(y - 29.5, x - 44.5), np.arctan2(y - 29.5, x - 44.5)
    # The amplitude vanishes at both cores, as in a rotating spiral.
    shape = np.tanh(ahead[0] / 3) * np.tanh(behind[0] / 3) * np.exp(1j * (ahead[1] - behind[1]))
    time = np.arange(400)[:, None, None]
    field = np.real(shape * np.exp(2j * np.pi * time / period)).astype(np.float32)
    every, strong = core_charges(analytic_signal(smooth(field, 2.0), period))
    inside = np.zeros((side, side), dtype=bool)
    inside[5:-5, 5:-5] = True  # The field is not periodic across the seam.
    assert (np.sort((every * inside).reshape(len(every), -1), axis=1)[:, [0, -1]] == [-1, 1]).all()
    assert (np.abs(every * inside).sum(axis=(1, 2)) == 2).all()
    assert not (strong * inside).any()
    spans = link(every * inside)
    assert spans.tolist() == [[0, len(every) - 1]] * 2


def test_link_reproduces_the_existing_tracker():
    rng = np.random.default_rng(0)
    fields = random_start(40, 7)
    field = advance(*fields, 40, 0.5, 0.996, EPSILON, 300, 50).astype(np.float32) / 50
    signal = analytic_signal(smooth(field + 0.02 * rng.standard_normal(field.shape), 1.0), 40)
    paths = tracks(signal, 40)
    assert len(paths) > 20
    assert link(core_charges(signal)[1]).tolist() == [[path[0][0], path[-1][0]] for path in paths]


def test_shorten_removes_whole_columns_of_every_field():
    rows, cols = 4, 20
    column = np.tile(np.arange(cols, dtype=float), rows)
    fields = [np.broadcast_to(column, (3, 2, rows * cols)).copy(), column.copy(), column.copy()]
    q, action, _ = shorten(fields, rows, 5, np.random.default_rng(0))
    kept = action.reshape(rows, 15)
    assert (kept == kept[0]).all() and (np.diff(kept[0]) > 0).all() and np.diff(kept[0]).max() == 2
    assert (q.reshape(3, 2, rows, 15) == kept[0]).all()


def test_windows_are_summarized_by_the_closing_stretch():
    assert describe_windows([0.9, 0.2, 0.8, 0.9])["sync_window"] == 2
    assert describe_windows([0.9, 0.9])["sync_window"] == 0
    waves = describe_windows([0.9, 0.9, 0.3])
    assert waves["sync_window"] == -1 and waves["sync_to_wave"] == 1
    assert describe_windows([0.9, 0.3, 0.2])["sync_to_wave"] == 0


def test_midpoint_and_lifetime_estimates():
    side = np.repeat(np.arange(20, 101, 10), 400)
    chance = 1 / (1 + np.exp((side - 57) / 6))
    outcome = np.random.default_rng(1).random(len(side)) < chance
    assert abs(logistic_midpoint(side, outcome) - 57) < 1
    # No spirals formed, spirals gone after 70 periods, and spirals still there after 120.
    runs = pd.DataFrame(dict(alpha=0.5, gamma=0.9, epsilon=0.01, side=50, periods_run=[50, 120, 120],
                             spirals_end=[10, 70, np.nan], fate=["synchrony", "plane wave", "spirals"]))
    row = lifetimes(runs).iloc[0]
    assert (row["spirals_formed"], row["spirals_ended"], row["ends_in_plane_wave"]) == (2, 1, 1)
    assert row["lifetime_periods"] == 50 + 100
    assert row["lifetime_low"] < 150 < row["lifetime_high"]


def test_spiral_end():
    nan = np.nan
    assert spiral_end([0.9, 0.2, 0.2, 0.8], [nan, 2, 2, nan]) == (3, "synchrony")
    assert spiral_end([0.9, 0.2, 0.1, 0.1], [nan, 2, 0, 0]) == (2, "plane wave")
    assert spiral_end([0.9, 0.2, 0.1], [nan, 4, 2]) == (-1, "spirals")
    assert spiral_end([0.9, 0.9], [nan, nan]) == (0, "synchrony")
