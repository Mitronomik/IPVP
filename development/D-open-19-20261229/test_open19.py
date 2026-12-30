import json
import unittest
import numpy as np
from agent19 import Builder, execute, matched, rng, Chain, solve
from world19 import World, mean, network, SEEDS
from trial19 import record, make, GROUPS, ablate


class Checks(unittest.TestCase):
    def setUp(self):
        self.w = World(46)

    def test_graph(self):
        for law in self.w.rules:
            word, i, b, m = law
            g = Chain(word, i, np.vstack([b, m]))
            x = self.w.x[:14]
            np.testing.assert_allclose(g.predict(x), mean(x, *law), atol=1e-14)
        with self.assertRaises(ValueError):
            execute(x, "S@C", 0)

    def test_delay(self):
        a = Builder("library", 41)
        for t in range(17):
            a.step(self.w.x[t], self.w.y[t])
        self.assertFalse(a.book)
        self.assertEqual(a.pending["n"], 5)
        b = Builder.load(json.loads(json.dumps(a.state())))
        x, y = self.w.x[17], self.w.y[17]
        p = a.step(x, y)
        q = b.step(x, y + 100)
        np.testing.assert_array_equal(p[0], q[0])
        self.assertEqual(p[-1][0], 12)

    def test_resume(self):
        a = Builder("library", 54)
        for t in range(430):
            a.step(self.w.x[t], self.w.y[t])
        b = Builder.load(json.loads(json.dumps(a.state())))
        for t in range(430, 650):
            p = a.step(self.w.x[t], self.w.y[t])
            q = b.step(self.w.x[t], self.w.y[t])
            np.testing.assert_array_equal(p[0], q[0])
            self.assertEqual(p[1:], q[1:])
        self.assertEqual(a.state(), b.state())

    def test_freeze(self):
        a = Builder("fixed", 58, ["MQ", "CCS"])
        for x, y in zip(self.w.x[:312], self.w.y[:312]):
            a.step(x, y)
        self.assertEqual(a.monitor.updates, 0)
        self.assertFalse(a.book)
        self.assertEqual(set(a.proposals()), {"MQ", "CCS"})

    def test_equal_lengths(self):
        w = ["SC", "QCM", "QQ"]
        z = matched(rng(50, 421), w, ["QQ"])
        self.assertEqual(z[0], "QQ")
        self.assertEqual(list(map(len, w)), list(map(len, z)))
        self.assertEqual(len(set(z)), len(w))

    def test_ancestry(self):
        w = self.w
        x, y = w.x[:32], w.y[:32]
        word, i, *_ = w.rules[0]
        g = Chain(word, i, solve(execute(x, word, i), y), True)
        self.assertFalse(ablate(w, 0, g, np.column_stack([x, y]), {word: (2, 1)})[-1])
        self.assertFalse(ablate(w, 0, g, np.column_stack([x, y]), {word: (0, i)})[-1])

    def test_smoke(self):
        w = World(65, "stable")
        net = network(SEEDS[0])
        z = record(w, [make(name, net, 65) for name in GROUPS])
        self.assertEqual(z["metrics"].shape[0], 9)
        self.assertTrue(np.isfinite(z["metrics"]).all())
