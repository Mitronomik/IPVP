import json
import unittest
import numpy as np
from agent26 import (
    Player,
    initialize,
    learn,
    values,
    rng,
    Task,
    world,
    continuation,
    stream,
)
from memory26 import Memory


def pending_choice():
    a = Player(7, "long", initialize(7))
    a.history = [(0, -1)]
    return a


class Tests(unittest.TestCase):
    def test_difference(self):
        x = rng(5, 1).normal(0, 1, (50, 18))
        a = np.tile([0, 2], (50, 1))
        w = initialize(5)
        fit, loss = learn(w, x, a, np.full(50, 0.2), 25)
        self.assertLess(loss[-1], loss[0])
        self.assertGreater((values(fit, x)[:, 0] - values(fit, x)[:, 2]).mean(), 0)
        reverse, _ = learn(w, x, a[:, ::-1], np.full(50, -0.2), 25)
        for u, v in zip(fit, reverse):
            np.testing.assert_allclose(u, v, atol=1e-12)

    def test_override_once(self):
        a = pending_choice()
        a.force = 3
        self.assertEqual(a.choose(2, 0.3, 0.2)[3], 3)
        self.assertIsNone(a.force)
        with self.assertRaises(RuntimeError):
            a.choose(3, 0.3, 0.3)

    def test_unavailable(self):
        a = pending_choice()
        a.force = 2
        with self.assertRaises(ValueError):
            a.choose(0, 0.1, 0.2)

    def test_pair_isolation(self):
        a = pending_choice()
        words = world(7)[0]
        task = Task(7, 0, words)
        layout, _, coins = stream(7, 0)
        original = a.maps[0].copy()
        moves = []
        for op in (0, 4):
            seq, loss = continuation(
                a, a.weights, op, 0, [task], layout, np.zeros(48, int), coins
            )
            self.assertEqual(seq.shape, (48, 4))
            self.assertTrue(0 <= loss <= 1)
            self.assertTrue((seq[:, 0] != seq[:, 1]).all())
            self.assertEqual(seq[0, 3], op)
            moves.append(seq)
        self.assertEqual(len(a.maps), 1)
        self.assertEqual(a.t, 0)
        np.testing.assert_array_equal(original, a.maps[0])

    def test_api(self):
        words = world(7)[0]
        m = Memory(words, pending_choice())
        t = Task(7, 0, words)
        calls = []

        def read(i):
            calls.append(i)
            return words[i]

        _, decision = m.select(t.x[:48], t.y[:48], read)
        with self.assertRaises(RuntimeError):
            m.state()
        self.assertEqual(calls, list(decision[:2]))
        obs = m.observe(t.x[48:64], t.y[48:])
        np.testing.assert_allclose(obs, [t.read(i)[0] for i in calls])
        b = Memory.load(json.loads(json.dumps(m.state())))
        self.assertEqual(m.agent.choose(2, 0.4, 0.3), b.agent.choose(2, 0.4, 0.3))


if __name__ == "__main__":
    unittest.main()
