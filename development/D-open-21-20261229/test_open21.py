import json
import unittest
import numpy as np
from agent21 import Agent, Gate, Ranker, rng, propose
from measure21 import masks
from run21 import record
from world21 import World


class Checks(unittest.TestCase):
    def setUp(self):
        self.words = ["CQ", "QM", "SC", "MSC", "QMCC", "MS", "CC"]
        self.agent = Agent(self.words, Ranker(29), Gate(51), 72)
        self.w = World(72, self.words)

    def test_resume(self):
        for j in range(109):
            self.agent.observe(self.w.x[j], self.w.y[j])
        b = Agent.load(json.loads(json.dumps(self.agent.state())))
        for x, y in zip(self.w.x[109:181], self.w.y[109:181]):
            np.testing.assert_array_equal(self.agent.predict(x), b.predict(x))
            self.agent.observe(x, y)
            b.observe(x, y)
        self.assertEqual(self.agent.state(), b.state())

    def test_clock(self):
        self.assertEqual(
            list(self.w.windows())[:3], list(World(72, self.words, True).windows())[:3]
        )
        self.assertEqual(sum(j - i for i, j, _ in self.w.windows()), len(self.w.x) - 60)

    def test_fault(self):
        w = self.w
        args = (self.words, self.agent.ranker, w.x[:60], w.y[:60])
        a = propose(*args)
        b = propose(*args, np.roll(np.arange(len(self.words)), 1))
        self.assertNotEqual(a.ids[1], b.ids[1])
        for j in (0, 1, 3):
            np.testing.assert_array_equal(a.graphs[j].weights, b.graphs[j].weights)

    def test_hidden(self):
        def simulate():
            return record(self.w, self.agent, [Gate(71), Gate(71)], "train")

        self.w.x = self.w.x[:180]
        a = simulate()
        self.w.target[:] += 20
        b = simulate()
        for k in a:
            if k != "mse":
                np.testing.assert_array_equal(a[k], b[k])
        self.w.y[60:] += 4
        c = simulate()
        for k in ("score", "choices", "keys"):
            np.testing.assert_array_equal(b[k][0], c[k][0])

    def test_labels(self):
        z = dict(
            mse=np.array([[1.0, 0.1, 0.8, 0.2], [0.0, 0.04, 0.03, 0.05]]),
            score=np.array([[0.0, 0.8, 0.1, 0.4], [0.0, -0.1, -0.2, -0.3]]),
            choices=np.array([[0, 1, 2, 3, 1], [0, 1, 2, 3, 0]]),
            keys=np.zeros((2, 4, 2, 2), int),
        )
        z["keys"][:, 0] = -1
        m = masks([z])
        self.assertEqual(m["fixed"].tolist(), [True, False])
        self.assertEqual(m["blocked"].tolist(), [False, True])

    def test_no_observations(self):
        x = rng(5).normal(size=4)
        np.testing.assert_array_equal(self.agent.predict(x), np.zeros(2))
