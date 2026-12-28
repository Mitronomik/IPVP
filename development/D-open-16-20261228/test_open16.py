import json
import unittest
import numpy as np
from agent16 import Agent, Graph, blank, rng, waves
from world16 import World
from trial16 import exam


def constant(accept):
    return dict(
        a=np.zeros((12, 48)),
        b=np.zeros(48),
        c=np.zeros((48, 2)),
        e=np.eye(2)[int(accept)],
        mu=np.zeros(12),
        sd=np.ones(12),
    )


class Tests(unittest.TestCase):
    def test_prequential(self):
        r = rng(7, 199)
        a = Agent("learned", constant(True))
        for _ in range(30):
            a.step(r.normal(size=4), r.normal(size=2))
        b = Agent.load(json.loads(json.dumps(a.state())), a.net)
        x = r.normal(size=4)
        np.testing.assert_array_equal(
            a.step(x, np.ones(2))[0], b.step(x, np.zeros(2))[0]
        )

    def test_signs(self):
        w = World(8, "mix")
        self.assertEqual(len(set(map(frozenset, w.sets[:10]))), 10)
        for j in range(4, 10):
            a, b, c = w.sets[j]
            np.testing.assert_array_equal(w.weight(j, c), -w.w[c])
            self.assertNotEqual(a % 2, b % 2)
            self.assertEqual(sum(bool(set(v) & set(w.sets[j])) for v in w.sets[:4]), 3)

    def test_gates(self):
        x = rng(13, 201).uniform(-1, 1, (48, 4))
        y = waves(x, (4,))
        prior = Graph((4,), np.vstack([np.zeros((4, 2)), 0.98 * np.eye(2)]), (0,))
        for use in (True, False):
            a = Agent("learned", constant(use))
            a.bank = [(1, prior)]
            a.t = 50
            g = a.route(x, y)
            self.assertEqual(g.src, (int(use),))
            if use:
                np.testing.assert_array_equal(g.block(0), prior.block(0))
        np.testing.assert_array_equal(prior.block(0), 0.98 * np.eye(2))

    def test_strict_provenance(self):
        w = World(9, "mix")
        keys = w.sets[4]
        g = Graph(keys, np.vstack([w.base, *[w.weight(4, k) for k in keys]]), (1, 2, 0))
        self.assertTrue(exam(w, 4, g, 32, {1: g, 2: g}, set())["assembled"])
        for bank, hist in (({1: g}, set()), ({1: g, 2: g}, {frozenset(keys)})):
            self.assertFalse(exam(w, 4, g, 32, bank, hist)["assembled"])
        g.src = (1, 1, 0)
        self.assertFalse(exam(w, 4, g, 32, {1: g}, set())["assembled"])

    def test_edge(self):
        w = World(10, "link")
        keys = w.sets[4]
        g = Graph(
            keys,
            np.vstack([w.base, *[w.weight(4, k) for k in keys], w.link[0]]),
            (0, 0, 0),
            (0, 1),
        )
        self.assertTrue(exam(w, 4, g, 64, {}, set())["useful_edge"])
        np.testing.assert_allclose(g.predict(w.x[:10]), w.mean(4, w.x[:10]), atol=1e-14)

    def test_budget(self):
        a = Agent("scratch", rate=40)
        for i in range(25):
            a.step(np.ones(4), np.zeros(2))
        self.assertGreater(a.skips, 0)
        self.assertLessEqual(a.used, 25 * 40)
        with self.assertRaises(ValueError):
            Agent("large", space=10)
        a.bank = [(2, blank(10))]
        a.space = a.storage() - 1
        a.reserve()
        self.assertFalse(a.bank)
