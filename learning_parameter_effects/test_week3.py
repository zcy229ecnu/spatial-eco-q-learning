"""Regression checks for the Week 3 interventions."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

import scan
import week3_confirm as w
import week3_merge as merge


class Controls(unittest.TestCase):
    def setUp(self):
        self.nb = scan.init_neighbor(400, 20)
        self.start = scan.initial(self.nb, 5101)
        self.stream = 55_101

    def test_original_and_single(self):
        for reward, state in ((True, True), (True, False), (False, False), (False, True)):
            with self.subTest(reward=reward, state=state):
                a, b = w.copy_arrays(self.start), w.copy_arrays(self.start)
                trace, digest = scan.advance_switches(
                    *a, self.nb, w.ALPHA, w.GAMMA, 900, 0.6, reward, state, self.stream)
                _, data, counts = w.run(b, self.nb, 0.6, self.stream, 900,
                                        single=not state, fixed=None if reward else scan.R_MAX)
                for x, y in zip(a, b):
                    np.testing.assert_array_equal(x, y)
                np.testing.assert_array_equal(data["trace"], trace)
                np.testing.assert_array_equal(data["action_digest"], digest)
                self.assertEqual(counts.sum(), 600 * len(self.nb))
                if not state:
                    self.assertEqual(counts[2, 2], counts.sum())

    def test_first_decision_and_bootstrap_use_shifted_boundary(self):
        # Keep every site close to 0.60 at t=1. Only row 2 favours cooperation.
        for upper, row, action in ((0.55, 2, 1), (0.80, 1, 0)):
            q, a, s, e = w.copy_arrays(self.start)
            q[:] = [[0, 0], [4, 0], [0, 6]]
            s.fill(0)
            e.fill(0.60)
            with (patch.object(scan, "BLOCK", 1), patch.object(scan, "EPSILON", 0.0),
                  np.errstate(over="ignore")):  # expected uint64 digest wraparound
                scan.advance_week3.py_func(q, a, s, e, self.nb, 1., 0.5, 1, 0.6,
                                           0, 0, upper, 0., None, self.stream, None, 0)
            np.testing.assert_array_equal(a, action)
            np.testing.assert_array_equal(s, row)
            expected = (6.4 - 1 + 3) if action else 2
            np.testing.assert_allclose(q[:, row, action], expected)

    def test_external_rows_ignore_environment_and_preserve_exploration(self):
        transitions = np.array([[80, 20, 0], [19, 61, 20], [0, 20, 180]])
        external = w.markov(transitions)
        # With identical frozen rows every trajectory must use the same actions.
        results = []
        with patch.object(w, "ALPHA", 0.):
            for theta, control in ((0.35, external), (1., external), (1., None)):
                arrays = w.copy_arrays(self.start)
                arrays[0][:] = [1, 0]
                arrays[0][::2] = [0, 1]
                results.append(w.run(arrays, self.nb, theta, self.stream, 900,
                                     external=control, external_seed=42))
        for _, data, _ in results[1:]:
            np.testing.assert_array_equal(results[0][1]["action_digest"], data["action_digest"])
        np.testing.assert_array_equal(results[0][2], results[1][2])
        np.testing.assert_array_equal(results[0][1]["state"], results[1][1]["state"])
        self.assertNotEqual(results[0][0]["pre_env"], results[1][0]["pre_env"])

    def test_complete_shard_and_replay(self):
        seed, theta = 5101, 0.6
        with (TemporaryDirectory() as tmp, patch.object(scan, "SIDE", 20),
              patch.multiple(w, ROUNDS=900, PILOT=450),
              patch.multiple(merge, ROUNDS=900, PILOT=450, SEEDS=[seed], THETAS=[theta])):
            pilot, rows = w.experiment((seed, theta, self.start, scan.initial(self.nb, seed + 1000),
                                        self.nb, None, Path(tmp)))
            prior = []
            for reward in (0, 1):
                for state in (0, 1):
                    row, payload, _ = w.run(w.copy_arrays(self.start), self.nb, theta, self.stream, 900,
                                            fixed=None if reward else scan.R_MAX, single=not state)
                    path = Path(tmp) / f"theta_{theta:g}_R{reward}S{state}_0900k.npz"
                    np.savez(path, seed=[seed], theta=theta, rounds=900,
                             **{k: v[None] for k, v in payload.items()})
                    prior.append(dict(row, seed=seed, theta=theta, R=reward, S=state))
            frame = pd.DataFrame(rows)
            pilots, old = pd.DataFrame([pilot]), pd.DataFrame(prior)
            merge.check_arrays(Path(tmp), frame)
            merge.validate(frame, pilots, old)
            merge.check_week2([Path(tmp)], frame, old)
            wrong_start = frame.copy()
            wrong_start.loc[frame.condition == "branch_10", "initial_q_sha256"] = "invalid"
            with self.assertRaisesRegex(ValueError, "Wrong trained Q"):
                merge.check_week2([Path(tmp)], wrong_start, old)
            with self.assertRaises(ValueError):
                merge.validate(pd.concat([frame, frame]), pilots, old)
            wrong_stream = frame.copy()
            wrong_stream.loc[frame.condition == "external_11", "external_seed"] = self.stream
            with self.assertRaises(AssertionError):
                merge.validate(wrong_stream, pilots, old)
            shared_q = self.start[0].copy()
            shared_q[:, :2] = shared_q[:, 2:3]
            indexed = frame.set_index("condition")
            for name in ("shared_11", "shared_01"):
                self.assertEqual(indexed.loc[name, "initial_q_sha256"], w.digest_array(shared_q))
            for r in (0, 1):
                trained = w.copy_arrays(self.start)
                w.run(trained, self.nb, theta, self.stream, 900, single=True,
                      fixed=scan.R_MAX if r == 0 else None)
                trained[0][:, :2] = trained[0][:, 2:3]
                self.assertEqual(indexed.loc[f"branch_{r}1", "initial_q_sha256"],
                                 w.digest_array(trained[0]))
            by_seed, ci = merge.contrasts(frame, old)
            self.assertAlmostEqual(by_seed.branch_I.iloc[0],
                                   by_seed.branch_gain.iloc[0] - by_seed.branch_fixed_gain.iloc[0])
            np.testing.assert_allclose(ci.ci95_low, ci.ci95_high)
            self.assertEqual(len(merge.audit_visits(frame, pilots)), 3)


if __name__ == "__main__":
    unittest.main()
