"""Regression tests for spatial diagnostics and the unmodified reference dynamics."""
import unittest

import numpy as np

from simulate import BLOCK, SETTINGS, record, scan


class Replay(unittest.TestCase):
    def test_identical_trajectory(self):
        for size, theta in [(50, 0.60), (100, 1.)]:
            nb = scan.init_neighbor(size**2, size)
            for alpha, gamma in (*SETTINGS, (.5, 0.)):
                for multi in [0, 1]:
                    initial = scan.initial(nb, 5101)
                    reference = tuple(x.copy() for x in initial)
                    trace, digest, stats, tiles, probe = record(
                        *initial, nb, size, alpha, gamma, 1000, theta, multi, 55101, True)
                    expected = scan.advance_switches(*reference, nb, alpha, gamma, 1000,
                                                     theta, True, multi, 55101)
                    for a, b in zip((*initial, trace, digest), (*reference, *expected)):
                        np.testing.assert_array_equal(a, b)
                    np.testing.assert_array_equal(tiles[:, :, 0].sum(axis=1)/(size**2*BLOCK), trace[:, 0])
                    np.testing.assert_array_equal(stats[:, 12:].sum(axis=1), size**2)
                    if multi:
                        np.testing.assert_array_equal(stats[1:, 3], stats[:-1, 0])
                    else:
                        self.assertFalse(stats[:, 3].any())
                        self.assertTrue(np.isnan(stats[:, 9:11]).all())
                        np.testing.assert_array_equal(stats[1:, 11], 1)
                    last = np.full(3, -1)
                    for t, obs in enumerate(probe):
                        np.testing.assert_array_equal(obs[:3], np.where(last == -1, -1, t-last))
                        last[int(obs[3])] = t

    def test_pre_decision(self):
        side = 20
        nb = scan.init_neighbor(side**2, side)
        q, a, s, e = scan.initial(nb, 5101)
        q[:, :, 1] = np.arange(3) + 2
        q[:, :, 0] = 0.
        e[:200], e[200:] = .25, .2
        expected = (e + e[nb].sum(axis=1) < 1.25).mean()
        s.fill(0)
        _, _, stats, _, probe = record(q, a, s, e, nb, side, .5, .996, BLOCK, .6, 1, 55101, True)
        self.assertEqual(stats[0, 1], np.float32(expected))
        self.assertEqual(stats[0, 2], 2.)
        np.testing.assert_array_equal(probe[0], [-1, -1, -1, 0, 2])


if __name__ == "__main__":
    unittest.main()
