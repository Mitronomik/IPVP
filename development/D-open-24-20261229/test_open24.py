import json
import unittest
import numpy as np
from agent24 import Agent, complete, known
from memory24 import Memory
from trial24 import Task, setup, damage


def partial():
    a = Agent(5)
    m = np.roll(np.eye(6), 1, axis=1)
    m[5] = 0
    a.maps.append(m)
    a.count.append(np.zeros(6, dtype=int))
    a.born.append(3)
    a.active = 1
    return a


class Tests(unittest.TestCase):
    def test_partial(self):
        a = partial()
        self.assertFalse(complete(a.maps[1]))
        self.assertEqual(known(a.maps[1]).sum(), 5)
        a.choose(5, 0.1, 0.3)
        a.observe([0.004, 0.2], 0.1)
        self.assertTrue(complete(a.maps[1]))

    def test_open_before_repair(self):
        a = partial()
        a.choose(1, 0.1, 0.3)
        a.observe([0.3, 0.004], 0.2)
        self.assertEqual(a.choose(1, 0.1, 0.3)[3], 3)
        self.assertEqual(a.count[1][1], 1)

    def test_local(self):
        a = partial()
        a.method = (
            "strict"  # isolate row update, block allocation of an incomplete successor
        )
        before = a.maps[1].copy()
        for _ in range(2):
            a.choose(1, 0.1, 0.3)
            a.observe([0.3, 0.004], 0.2)
        np.testing.assert_array_equal(
            a.maps[1][[0, 2, 3, 4, 5]], before[[0, 2, 3, 4, 5]]
        )
        self.assertFalse(np.array_equal(a.maps[1][1], before[1]))

    def test_damage(self):
        a = partial()
        (x, y), k = damage(a, np.roll(np.arange(6), 1), 5)
        self.assertEqual(k, 0)
        self.assertFalse(y.repair)
        self.assertTrue(x.repair)
        np.testing.assert_array_equal(x.maps, y.maps)
        self.assertEqual(np.count_nonzero((a.maps[1] != x.maps[1]).any(1)), 1)

    def test_freeze(self):
        a = partial()
        b = a.fork()
        for i in range(20):
            b.choose(i % 5, 0.1, 0.3)
            b.observe([0.3, 0.2], 0.1)
        np.testing.assert_array_equal(a.maps, b.maps)
        np.testing.assert_array_equal(a.gate.w, b.gate.w)

    def test_decision(self):
        a = partial()
        a.history = [(1, -1)]
        a.gate.w[0] = 0.8
        b = a.fork(lock=False)
        b.method = "strict"
        self.assertEqual(a.choose(2, 0.1, 0.2)[3], 3)
        self.assertEqual(b.choose(2, 0.1, 0.2)[3], 0)

    def test_continue(self):
        words, *_ = setup(5)
        m = Memory(words, partial())
        task = Task(5, 0, words)
        calls = []

        def read(i):
            calls.append(i)
            return words[i]

        _, choice = m.select(task.x[:48], task.y[:48], read)
        self.assertEqual(len(set(calls)), 2)
        self.assertEqual(calls, list(choice[:2]))
        with self.assertRaises(RuntimeError):
            m.state()
        losses = m.observe(task.x[48:64], task.y[48:])
        np.testing.assert_allclose(losses, [task.read(i)[0] for i in calls])
        m2 = Memory.load(json.loads(json.dumps(m.state())))
        self.assertEqual(m2.agent.choose(2, 0.1, 0.3), m.agent.choose(2, 0.1, 0.3))

    def test_immutable_initial(self):
        a = Agent(3)
        for t in range(25):
            a.choose(t % 6, 0.1, 0.3)
            a.observe([0.3, 0.2], 0.1)
        np.testing.assert_array_equal(a.maps[0], np.eye(6))
        self.assertTrue(a.gate.w.any())


if __name__ == "__main__":
    unittest.main()
