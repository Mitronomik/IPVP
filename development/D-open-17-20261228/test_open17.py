import json
import unittest
import numpy as np
from agent17 import Adaptive, Judge, Graph, make, rng, D, SPACE, RATE
from world17 import Stream, network, SEEDS
from measure17 import analyze
from trial17 import FIELDS


class Tests(unittest.TestCase):
    def setUp(self):
        self.net = network(SEEDS[0])
        self.w = Stream(71, "mixed")

    def test_seed_separation(self):
        for j in (4, 9, 14, 19):
            self.assertEqual(sorted(self.w.kinds[j : j + 5]), list(range(1, 6)))
        for j, (kind, k, w, e) in enumerate(self.w.laws):
            g = Graph(
                k,
                np.vstack([self.w.base, w.reshape(-1, 2)] + ([] if e is None else [e])),
                (0,) * len(k),
                () if e is None else (0, 1),
            )
            np.testing.assert_allclose(
                g.predict(self.w.x[:5]), self.w.mean(j, self.w.x[:5]), atol=1e-14
            )
        self.assertTrue(set(SEEDS).isdisjoint({71}))

    def test_future_blind_and_delayed(self):
        a = make("online", self.net, 1)
        for t in range(17):
            a.step(self.w.x[t], self.w.y[t])
        self.assertEqual(a.judge.steps, 0)
        b = Adaptive.load(json.loads(json.dumps(a.state())), self.net)
        self.assertEqual(a.pending["count"], 5)
        pred, _, done = a.step(self.w.x[17], self.w.y[17])
        np.testing.assert_array_equal(pred, b.step(self.w.x[17], self.w.y[17] + 10)[0])
        self.assertEqual(done[0], 12)
        self.assertEqual(a.judge.steps, 1)
        self.assertFalse(np.array_equal(a.judge.v, b.judge.v))

    def test_resume_and_budget(self):
        a = make("online", self.net, 2)
        for t in range(470):
            a.step(self.w.x[t], self.w.y[t])
        b = Adaptive.load(json.loads(json.dumps(a.state())), self.net)
        for t in range(470, 600):
            p = a.step(self.w.x[t], self.w.y[t])
            q = b.step(self.w.x[t], self.w.y[t])
            np.testing.assert_array_equal(p[0], q[0])
            self.assertEqual(p[1], q[1])
        self.assertEqual(a.state(), b.state())
        self.assertLessEqual(a.used, RATE * a.t)
        self.assertLessEqual(a.peak, SPACE)

    def test_freeze(self):
        a = make("frozen", self.net, 13)
        v = a.judge.vector().copy()
        for x, y in zip(self.w.x[:300], self.w.y[:300]):
            _, _, r = a.step(x, y)
            if r:
                self.assertEqual(r[2], r[3])
        self.assertGreater(a.judge.steps, 2)
        np.testing.assert_array_equal(v, a.judge.vector())

    def test_learn(self):
        r = rng(5, 6)
        j = Judge(71)
        f = r.normal(size=(4, D))
        base = np.ones(4)
        err = np.array([0.02, 0.1, 0.15, 0.25])
        a = j.a.copy()
        for _ in range(40):
            j.learn(f, base, err, 0.065)
        self.assertFalse(np.array_equal(j.a, a))
        self.assertEqual(j.scores(f, base).argmin(), 0)

    def test_failure_is_retained(self):
        m = np.ones((12, 10, len(FIELDS)))
        kinds = np.tile([0] * 4 + [1, 2, 3, 4, 5] * 4, (12, 1))
        v = analyze(m, np.ones((12, 10, 24)), np.zeros((12, 10, 24, 5)), kinds, 8)
        self.assertFalse(v["criteria"]["performance"])
        self.assertFalse(v["criteria"]["v07"])
