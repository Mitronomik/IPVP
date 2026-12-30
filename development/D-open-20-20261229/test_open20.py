import unittest
import numpy as np
from agent20 import Ranker, Window, execute, solve, rng
from world20 import TRAIN, stream
from run20 import evaluate, train


class Checks(unittest.TestCase):
    def setUp(self):
        self.words = ["CQ", "MS", "MQM", "CCQ", "QM", "SC", "QS", "CSS"]
        self.a = Ranker(13)
        self.x = rng(60).uniform(-1, 1, (64, 4))
        self.y = rng(61).normal(size=(64, 2))
        self.w = Window(self.words, self.x[:48], self.y[:48])

    def test_graph(self):
        for i, k in enumerate(self.words):
            for j in range(4):
                np.testing.assert_allclose(
                    self.w.design(((i, j),)), execute(self.x[:48], k, j)
                )
        g = self.w.fit(((1, 1), (3, 2)))
        np.testing.assert_allclose(
            g.predict(self.x[:48]), self.w.design(((1, 1), (3, 2))) @ g.weights
        )

    def test_batch(self):
        codes = [(), ((0, 3),), ((0, 2), (2, 1))]
        val, _ = self.w.scores(codes)
        for k, v in zip(codes, val):
            h = self.w.design(k)
            err = np.mean((h[32:] @ solve(h[:32], self.y[:32]) - self.y[32:48]) ** 2)
            self.assertAlmostEqual(err + 0.0015 * (h.shape[1] - 4), v)

    def test_future(self):
        a, b = [Ranker(13), Ranker(13)], [Ranker(13), Ranker(13)]
        p = train(13, self.words, 0, a, self.x, self.y)
        self.y[48:] += 10
        q = train(13, self.words, 0, b, self.x, self.y)
        for k in ("seen", "chosen", "graph"):
            np.testing.assert_array_equal(p[k], q[k])
        self.assertFalse(np.array_equal(p["gains"], q["gains"]))

    def test_exam(self):
        state = self.a.state()
        args = (self.w, [self.a, self.a], [("SC", 2)], self.x)
        p = evaluate(*args, self.y, 13, 0)
        q = evaluate(*args, self.y * 10, 13, 0)
        for k in ("ids", "active", "output"):
            np.testing.assert_array_equal(p[k], q[k])
        self.assertEqual(self.a.state(), state)

    def test_split(self):
        seen = set()
        for t, (kind, keys, *_) in enumerate(stream(61, self.words)):
            pair = frozenset(w for w, _ in keys)
            if kind == 1:
                if t < TRAIN:
                    seen.add(pair)
                else:
                    self.assertNotIn(pair, seen)
            if kind == 2:
                self.assertNotIn(keys[0][0], self.words)

    def test_empty(self):
        w = Window([], self.x[:32], self.y[:32], 12)
        self.assertEqual(self.a.retrieve(w), [])
        self.assertEqual(w.search([])[0].keys, ())
