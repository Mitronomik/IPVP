import json
import unittest
import numpy as np
from agent22 import Agent, rng
from trial22 import Task, schedule, frozen
from measure22 import delay

WORDS = ["SS", "MC", "QQ", "CC", "QSC", "CSM"]


class Checks(unittest.TestCase):
    def test_blind(self):
        a, b = Agent(9), Agent(9)
        u = Task(89, 0, WORDS)
        v = Task(89, 0, WORDS)
        v.target[:] += 20
        v.key = (v.key + 1) % 6
        first = u.step(a, np.arange(6))
        other = v.step(b, np.arange(6))
        self.assertEqual(first[:-2], other[:-2])
        self.assertEqual(a.state(), b.state())

    def test_first(self):
        a, b = Agent(91), Agent(91)
        u = Task(91, 5, WORDS)
        first = u.step(a, np.arange(6))
        other = u.step(b, np.roll(np.arange(6), 1))
        self.assertEqual(first[:5], other[:5])
        self.assertNotEqual(first[0], first[1])

    def test_restore(self):
        a = Agent(34)
        for j in range(40):
            task = Task(41, j, WORDS)
            task.step(a, np.arange(6))
        b = Agent.load(json.loads(json.dumps(a.state())))
        for t in range(40, 70):
            task = Task(41, t, WORDS)
            p = np.roll(np.arange(6), 1)
            self.assertEqual(task.step(a, p), task.step(b, p))
        self.assertEqual(a.state(), b.state())

    def test_freeze(self):
        a = Agent(15)
        c, p = schedule(99)
        self.assertTrue(
            np.all(p[0] != p[1]) and np.all(p[1] != p[2]) and np.all(p[2] != p[0])
        )
        for clone in frozen(a, c):
            for t in range(10):
                Task(64, t, WORDS).step(clone, p[1])
            np.testing.assert_array_equal(clone.maps, a.maps)
            np.testing.assert_array_equal(clone.judge.w, a.judge.w)
            np.testing.assert_array_equal(clone.judge.p, a.judge.p)

    def test_archive(self):
        a = Agent(12)
        a.maps[0][:] = np.roll(np.eye(6), 1, axis=1)
        for t in range(18):
            q = t % 6
            first, probe, *_ = a.choose(q, *rng(13, t).random(2))
            a.observe([float(first != (q + 1) % 6), float(probe != (q + 1) % 6)], 1.0)
        self.assertGreater(len(a.maps), 2)
        with self.assertRaises(ValueError):
            a.maps[-1][0, 0] = 0

    def test_delay(self):
        self.assertEqual(delay(np.ones(9)), 8)
        self.assertEqual(delay(np.zeros(9)), 10)
