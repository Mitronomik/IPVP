import unittest
import json
import numpy as np
from agent15 import Stream, rng, design, fit, predict, proposals
from world15 import segment, law


def constant(action):
    return dict(
        a=np.zeros((11, 48)),
        b=np.zeros(48),
        c=np.zeros((48, 3)),
        e=np.eye(3)[action],
        mu=np.zeros(11),
        sd=np.ones(11),
    )


class Checks(unittest.TestCase):
    def test_prequential(self):
        x, y, *_ = segment(56, "open")
        a = Stream("heuristic")
        for t in range(41):
            a.step(x[t], y[t])
        b = Stream.load(a.state(), None)
        np.testing.assert_array_equal(
            a.step(x[41], y[41])[0], b.step(x[41], y[41] + 50)[0]
        )

    def test_resume(self):
        x, y, *_ = segment(25, "open")
        net = constant(1)
        a = Stream("learned", net)
        for t in range(403):
            a.step(x[t], y[t])
        b = Stream.load(json.loads(json.dumps(a.state())), net)
        for t in range(403, 719):
            np.testing.assert_array_equal(a.step(x[t], y[t])[0], b.step(x[t], y[t])[0])
        self.assertEqual(a.state(), b.state())

    def test_return(self):
        x = rng(5).uniform(-1, 1, (70, 4))
        np.testing.assert_array_equal(law(33, 8, x), law(33, 8, x))
        _, _, _, cuts, d = segment(6, "open")
        self.assertTrue(len(set(np.diff(cuts))) > 1)
        self.assertEqual(d[0], d[2])

    def test_capacity(self):
        x = rng(55).uniform(-1, 1, (128, 4))
        for d in (1, 18, 40):
            y = law(87, d, x)
            keys = tuple(range(max(16, d)))
            self.assertLess(
                np.mean((predict(x, keys, fit(x, y, keys)) - y) ** 2), 0.001
            )
        self.assertEqual(design(x, tuple(range(101))).shape, (128, 206))

    def test_candidate(self):
        x = rng(33).uniform(-1, 1, (70, 4))
        y = np.column_stack([np.sin(2 * np.pi * x[:, 0]), np.cos(2 * np.pi * x[:, 0])])
        opts, _, _ = proposals(x, y, (), 16)
        self.assertEqual(opts, [(), (2,)])
        self.assertEqual(proposals(x, y, (2,), 16)[0][2], ())

    def test_budget(self):
        x, y, *_ = segment(15, "stable")
        a = Stream("heuristic", rate=60)
        for u, v in zip(x, y):
            a.step(u, v)
            self.assertLessEqual(a.used, a.t * a.rate)
            self.assertLessEqual(a.storage(), a.space)
        self.assertGreater(a.skipped, 0)

    def test_no_archive(self):
        a = Stream("no_archive", constant(1))
        x, y, *_ = segment(57, "open")
        for u, v in zip(x[:400], y[:400]):
            a.step(u, v)
        self.assertEqual(a.archive, [])

    def test_scheduled(self):
        a = Stream("scheduled")
        x, y, *_ = segment(99, "open")
        for t in range(500):
            a.step(x[t], y[t])
            self.assertEqual(len(a.keys), (t + 1) // 64)
