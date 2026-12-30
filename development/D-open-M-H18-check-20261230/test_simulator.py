import unittest
from unittest.mock import patch

import numpy as np

import simulator as sim

SEED = sim.original.JOBS[0]


class SimulatorTests(unittest.TestCase):
    def test_namespace_and_bounds(self):
        keys = {
            sim._key(parent, split, i)
            for parent in sim.original.JOBS
            for split in ("train", "current", "old", "test")
            for i in (0, 1)
        }
        self.assertEqual(len(keys), 8 * len(sim.original.JOBS))
        c, d, e = sim.cuts(SEED, "old", 0)
        self.assertTrue(64 <= c <= 88 and 160 <= d <= 184 and 216 <= e <= 232)
        for args in [(0, "test", 0), (SEED, "bad", 0), (SEED, "test", -1)]:
            with self.assertRaises(ValueError):
                sim.cuts(*args)

    def test_four_step_fixture(self):
        # Two constant programs, one step per phase. No parent model or run.
        pair = np.stack([np.zeros((192, 2)), np.ones((192, 2))])
        sim._panel.cache_clear()
        self.addCleanup(sim._panel.cache_clear)
        with (
            patch.object(sim, "_predictions", return_value=(pair,) * 4),
            patch.object(sim, "_phases", return_value=((1, 2, 3), 0, 1)),
            patch.object(sim.trials, "N", 4),
        ):
            f, s, x, n = [sim.make_tape(SEED, "train", 0, p) for p in "FSXN"]
            self.assertEqual([q.role for q in f], [1, 1, 1, 1])
            self.assertEqual([q.role for q in s], [1, 1, 0, 0])
            self.assertEqual([q.role for q in x], [1, 1, 0, 1])
            for t, q in enumerate(n):
                self.assertEqual((q.t, q.role, q.gap), (t, -1, 1.0))
                self.assertEqual(q.check(0), q.desc[0])
                self.assertEqual(q.check(1), q.desc[0])
                self.assertIn(q.audit(0), range(5))
                np.testing.assert_array_equal(sorted(q.clean), [0, 1])
                np.testing.assert_array_equal(q.feedback, s[t].feedback)
                self.assertEqual(s[t].check(s[t].role), f[t].check(1))
            with self.assertRaises(ValueError):
                s[0].check(-1)
            with self.assertRaises(ValueError):
                s[0].audit(2)
            f[0].feedback[:] = -1
            retry = sim.make_tape(SEED, "train", 0, "F")
            other = sim.make_tape(SEED, "test", 0, "F")
            np.testing.assert_array_equal(retry[0].feedback, s[0].feedback)
            self.assertFalse(np.array_equal(retry[0].feedback, other[0].feedback))


if __name__ == "__main__":
    unittest.main()
