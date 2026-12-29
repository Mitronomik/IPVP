import unittest
import json
import numpy as np
from agent23 import Recall
from trial23 import archive, Task, library, PREV
from memory23 import Memory


class Tests(unittest.TestCase):
    def test_budget(self):
        a = Recall(1)
        for t in range(60):
            first, second, *_ = a.choose(t % 6, 0.1, 0.7)
            self.assertNotEqual(first, second)
            with self.assertRaises(RuntimeError):
                a.choose(1, 0.1, 0.1)
            a.observe([0.004, 0.2], 0.2)
        self.assertEqual(len(a.maps), 1)
        self.assertTrue(a.judge.w.any())

    def test_copy(self):
        a = Recall(2)
        snap = {}
        archive(snap, "", a)
        a.choose(0, 0.1, 0.1)
        a.observe([0.004, 0.4], 0.5)
        self.assertFalse(snap["w"].any())
        self.assertFalse(np.array_equal(snap["p"], a.judge.p))

    def test_birth(self):
        a = Recall(3)
        a.hist[0] = [0] * 6
        *_, created, _ = a.choose(0, 0.3, 0.2)
        self.assertEqual(created, 1)
        self.assertFalse(a.maps[1].any())
        a.observe([0.004, 0.25], 0.2)
        self.assertEqual(np.count_nonzero(a.maps[1]), 2)
        with self.assertRaises(ValueError):
            a.maps[0][0, 0] = 0

    def test_freeze(self):
        a = Recall(4)
        b = a.fork()
        for _ in range(12):
            b.choose(0, 0.1, 0.3)
            b.observe([0.5, 0.4], 0.2)
        self.assertEqual(len(b.maps), 1)
        self.assertNotEqual(b.hist, a.hist)
        np.testing.assert_array_equal(a.judge.w, b.judge.w)

    def test_no_growth(self):
        b = Recall(5).fork(freeze=False)
        for _ in range(10):
            b.choose(0, 0.1, 0.3)
            b.observe([0.5, 0.4], 0.2)
        self.assertTrue(b.judge.w.any())
        self.assertEqual(len(b.maps), 1)

    def test_api(self):
        words = library(PREV[0], 0)
        a = Memory(words, Recall(6))
        task = Task(6, 0, words)
        calls = []

        def read(i):
            calls.append(i)
            return words[i]

        _, choice = a.select(task.x[:48], task.y[:48], read)
        self.assertEqual(calls, list(choice[:2]))
        with self.assertRaises(RuntimeError):
            a.state()
        losses = a.observe(task.x[48:64], task.y[48:])
        np.testing.assert_allclose(losses, [task.read(i)[0] for i in calls])
        state = json.loads(json.dumps(a.state()))
        self.assertEqual(state, Memory.load(state).state())


if __name__ == "__main__":
    unittest.main()
