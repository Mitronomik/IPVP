import json
import unittest
import numpy as np
from agent27 import JOBS, CAP, THRESHOLD, Task, world, estimate, fit, FAM
from memory27 import Memory


class Tests(unittest.TestCase):
    def setUp(self):
        self.seed = JOBS[0]
        self.words = world(self.seed)[0]
        self.memory = Memory.fresh(self.seed, self.words)
        self.a = self.memory.agent

    def test_gate(self):
        a = self.a
        a.history = [(1, -1)]
        a.weights[2][:] = 0
        a.weights[3][:] = 0
        a.weights[3][3] = -1
        a.net[2][:] = 0
        a.net[3][:] = THRESHOLD
        ctx = a.info(1)
        self.assertEqual(a.decide(ctx, 0), 3)
        a.recent = [0]
        self.assertNotEqual(FAM[a.decide(ctx, 0)], 0)
        a.net[3][:] = -1
        self.assertEqual(a.decide(ctx, 0), 3)
        a.net[3][:] = 1
        a.recent = [0, 2, 1, 3]
        self.assertEqual(a.decide(ctx, 0), 3)
        a.maps.extend(np.zeros((6, 6)) for _ in range(CAP - 1))
        self.assertNotIn(4, a.info(1)[1])

    def test_mask(self):
        x = np.zeros(24)
        y = x.copy()
        y[10:] = 1
        self.assertEqual(estimate(self.a.net, x, True), estimate(self.a.net, y, True))
        self.assertNotEqual(estimate(self.a.net, x), estimate(self.a.net, y))

    def test_fit(self):
        x = np.zeros((4, 24))
        x[:, 10] = [-1, -1, 1, 1]
        w, e = fit(17, x, x[:, 10] * 0.1)
        self.assertLess(e[-1], e[0])
        self.assertTrue((estimate(w, x) * x[:, 10] > 0).all())

    def test_observation(self):
        m = self.memory
        for t in range(20):
            task = Task(self.seed, t, self.words)
            reads = []

            def read(j):
                reads.append(j)
                return self.words[j]

            _, move = m.select(task.x[:48], task.y[:48], read)
            self.assertEqual(len(set(reads)), 2)
            with self.assertRaises(RuntimeError):
                m.state()
            with self.assertRaises(RuntimeError):
                m.select(task.x[:48], task.y[:48], read)
            losses = m.observe(task.x[48:64], task.y[48:])
            np.testing.assert_allclose(losses, [task.read(j)[0] for j in move[:2]])
            with self.assertRaises(RuntimeError):
                m.observe(task.x[48:64], task.y[48:])
        self.assertEqual(len(m.agent.past), 16)
        self.assertEqual(
            Memory.load(json.loads(json.dumps(m.state()))).state(), m.state()
        )
