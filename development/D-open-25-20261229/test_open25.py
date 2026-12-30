import json
import unittest
import numpy as np
from agent25 import Agent, initialize, fit, values, rng, CAP
from memory25 import Memory
from trial25 import world, Task


def synthetic(k):
    w = initialize(5)
    w[2][:] = 0
    w[3][k] = -1
    a = Agent(5, "long", w)
    a.maps.append(np.roll(np.eye(6), 1, axis=1))
    a.born.append(7)
    a.active = 1
    a.history = [(1, -1)]
    a.evidence = [(1, 2, 1, 0, 1)]
    a.t = 8
    return a


class Tests(unittest.TestCase):
    def test_available(self):
        for k in range(5):
            a = synthetic(k)
            old = a.maps[1].copy()
            x, y, j, event = a.choose(3, 0.8, 0.2)
            self.assertEqual(event, k)
            self.assertNotEqual(x, y)
            if k == 1:
                self.assertEqual(j, 0)
            if k == 2:
                self.assertEqual(a.maps[1][1].argmax(), 1)
                np.testing.assert_array_equal(a.maps[1][2:], old[2:])
            if k == 3:
                self.assertEqual(y, 3)
            if k == 4:
                self.assertEqual(j, 2)
                self.assertFalse(a.maps[-1].any())

    def test_limit(self):
        a = synthetic(4)
        a.maps.extend([np.eye(6) for i in range(CAP - 2)])
        self.assertNotEqual(a.choose(2, 0.4, 0.2)[3], 4)

    def test_block(self):
        a = synthetic(4)
        a.can_grow = False
        self.assertNotEqual(a.choose(2, 0.1, 0.2)[3], 4)

    def test_train(self):
        x = rng(5, 1).normal(0, 1, (200, 18))
        action = np.arange(200) % 5
        target = np.array([0.1, 0.2, 0.3, 0.4, 0.5])[action]
        w, curve = fit(5, x, action, target)
        self.assertLess(curve[-1], curve[0] * 0.1)
        self.assertEqual(values(w, x).shape, (200, 5))
        self.assertFalse(np.array_equal(w[0], initialize(5)[0]))

    def test_prefix(self):
        _, c, _, _, L, w = world(5)
        np.testing.assert_array_equal(w[0, : c[4] + L], w[1, : c[4] + L])
        self.assertNotEqual(w[0, c[4] + L], w[1, c[4] + L])

    def test_no_feedback_leak(self):
        a = synthetic(0)
        a.choose(1, 0.1, 0.2)
        with self.assertRaises(RuntimeError):
            a.choose(1, 0.1, 0.2)
        a.observe([0.01, 0.3], 0.1)
        with self.assertRaises(RuntimeError):
            a.observe([0.01, 0.3], 0.1)

    def test_api(self):
        words = world(5)[0]
        m = Memory(words, synthetic(1))
        t = Task(5, 8, words)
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
