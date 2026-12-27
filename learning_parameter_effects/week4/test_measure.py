"""Synthetic checks for threshold ties, censoring, phase coherence and spatial alignment."""
import unittest

import numpy as np

from measure import DENOM, RADIUS, aligned, episodes, phases, survival


class LocalEvents(unittest.TestCase):
    def test_thresholds_and_open_spells(self):
        # The first spell starts during burn-in. Equality at the upper cut restores it.
        x = np.array([90, 69, 74, 69, 85, 70, 69, 72, 68, 85, 69])[:, None]
        self.assertEqual(episodes(x, 2, 70, 85), [(0, 6, 3, 1), (0, 10, 0, 0)])
        self.assertEqual(episodes(x[:1], 0, 70, 85), [])

    def test_kaplan_meier(self):
        median, rmst = survival(np.array([50, 50, 100, 150]), np.array([1, 0, 1, 1]), 200)
        self.assertEqual(median, 100)
        self.assertEqual(rmst, 50*(1+.75+.375))
        self.assertTrue(np.isnan(survival([50], [0], 100)[1]))
        self.assertTrue(np.isnan(survival([], [])[0]))

    def test_identical_tiles_and_periodic_neighbors(self):
        n = 2*RADIUS + 1
        fields = np.zeros((n, 25, 7))
        fields[:, 0, 0] = np.arange(n)*DENOM/n
        fields[:, [1, 4, 5, 20], 0] = DENOM
        events = np.array([[0, RADIUS, 1, 1], [4, RADIUS+1, RADIUS-1, 0]])
        profile, count = aligned(fields, events, 0, 5)
        self.assertEqual(count, 1)
        np.testing.assert_allclose(profile.cooperation, np.arange(n)/n)
        np.testing.assert_array_equal(profile.adjacent, 1.)
        self.assertEqual(profile.adjacent_onsets.iloc[RADIUS+1], .25)

    def test_phase(self):
        fc = np.tile(.6 + .3*np.cos(np.arange(200)*np.pi/20), (25, 1)).T
        self.assertAlmostEqual(phases(fc, 5)["coherence"], 1.)
        self.assertTrue(np.isnan(phases(fc*0, 5)["coherence"]))


if __name__ == "__main__":
    unittest.main()
