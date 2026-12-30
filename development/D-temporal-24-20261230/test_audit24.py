"""Cross-check primary and audit on generated paths including corrupted cases."""
import unittest
import numpy as np

import audit24 as audit
from test_time24 import artificial
import time24 as h


class TestAudit(unittest.TestCase):
    def test_streak_cutoff(self):
        ticks = [(1, True), (2, True), (4, False), (5, True), (8, True)]
        self.assertEqual(audit.streak(ticks, 2, 8), (2, -1))
        self.assertEqual(audit.streak(ticks, 2, 9), (2, 8))
        self.assertEqual(audit.streak(ticks, -1, 9), (-1, -1))

    def test_rebuild(self):
        d = artificial()
        data = h.metrics(d)
        data.update(h.reaction_times(d, data))
        gold = audit.rebuild(d, d["J"][..., 0])
        audit.compare(data, gold)
        audit.compare(dict(h.evaluate(data), input_sha256="trial"), audit.decide(gold, "trial"))
        data["first"][0, 4] = -1
        with self.assertRaises(AssertionError):
            audit.compare(data, gold)

    def test_replay(self):
        d = artificial()
        d["loss"].fill(.002)
        d["proposal"] = np.full((4, 12, 48, 4), -1)
        d["action"].fill(0)
        d["J"] = .002 + (d["route"] >= 2)*.0006
        audit.replay(d)
        d["action"][0, 0, 0, 7] = 1
        with self.assertRaises(AssertionError):
            audit.replay(d)
        d["action"][0, 0, 0, 7] = 0
        d["J"][0, 2, 2, 0] += .00001
        with self.assertRaises(AssertionError):
            audit.replay(d)

    def test_noisy_values(self):
        rng = np.random.default_rng(413)
        x = dict(seeds=artificial(128)["seeds"])
        for j in range(7):
            x[str(j)] = rng.normal(j/25, 1, 128)
        names = [str(j) for j in range(7)]
        a, b = audit.tests(x, names)
        u, v = h.family(x, names, x["seeds"][:, 0])
        audit.compare(u, a)
        self.assertEqual(b, v)


if __name__ == "__main__":
    unittest.main()
