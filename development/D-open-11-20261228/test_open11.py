import unittest
import json
import numpy as np
from agent11 import refit, heuristic, Agent
from world11 import setup, sampler, SEEDS, MODES, world, forks


class Checks(unittest.TestCase):
    def setUp(self):
        self.sample = sampler(SEEDS[0])
        self.agent, self.answers, self.exam = setup(72, "gap", self.sample)

    def test_isolation(self):
        a = self.agent
        state = a.state()
        f, j = a.inspect()
        forks(a, j, self.answers, self.exam)
        self.assertEqual(state, a.state())
        x, y = a.inspect()
        np.testing.assert_array_equal(x, f)
        self.assertEqual(y, j)

    def test_ask(self):
        a = self.agent
        seen = []

        def sensor(j):
            seen.append(j)
            return self.answers[j]

        a.apply(1, 2, sensor)
        self.assertEqual(seen, [2])
        self.assertEqual(len(a.x), 65)
        with self.assertRaises(ValueError):
            a.apply(1, 2, sensor)
        c = a.model.core.C.copy()
        refit(a.model, a.x, a.y)
        np.testing.assert_allclose(c, a.model.core.C, atol=1e-12)

    def test_update(self):
        a, _, _ = setup(77, "backlog", self.sample)
        c = a.model.core.C.copy()
        a.apply(2, -1, None)
        self.assertFalse(np.array_equal(a.model.core.C, c))
        self.assertEqual(a.model.core.n, 4)
        a.apply(3, -1, None)
        self.assertEqual(a.model.core.n, 7)
        self.assertEqual(len(a.x), 64)
        a.apply(3, -1, None)
        with self.assertRaises(ValueError):
            a.apply(3, -1, None)

    def test_restore(self):
        a = self.agent
        a.apply(1, 1, self.answers.__getitem__)
        b = Agent.restore(json.loads(json.dumps(a.state())), self.sample, None)
        for obj in (a, b):
            obj.apply(3, -1, None)
            obj.apply(0, -1, None)
        self.assertEqual(a.state(), b.state())

    def test_paired(self):
        x, y, m, ans, (u, v) = world(78, MODES[0])
        for mode in MODES[1:]:
            w = world(78, mode)
            np.testing.assert_array_equal(m, w[2])
            np.testing.assert_array_equal(u, w[-1][0])
        self.assertEqual(heuristic(self.agent.inspect()[0]), 1)

    def test_stop(self):
        a = self.agent
        a.apply(0, -1, None)
        with self.assertRaises(RuntimeError):
            a.inspect()
        with self.assertRaises(ValueError):
            a.apply(1, 1, self.answers.__getitem__)
