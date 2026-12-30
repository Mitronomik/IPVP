import unittest
from pathlib import Path
import json
import numpy as np
from memory22 import Memory
from trial22 import Task
from agent22 import Agent


class MemoryTest(unittest.TestCase):
    def test_return(self):
        a = Memory.saved()
        seed = a.agent.seed
        with np.load(Path("raw") / f"life{seed}.npz") as f:
            start = int(f["cuts"][2])
            rows = f["rows"][0]
        self.assertEqual(a.agent.t, start)
        for t in range(start, start + 24):
            u = Task(seed, t, a.words)
            requests = []

            def read(i):
                requests.append(i)
                return a.words[i]

            g, decision = a.select(u.x[:48], u.y[:48], read)
            self.assertEqual(requests, list(decision[:2]))
            np.testing.assert_array_equal(decision, rows[t, 0, :5])
            self.assertAlmostEqual(
                np.mean((g.predict(u.x[64:]) - u.target[64:]) ** 2), rows[t, 0, 8]
            )
            np.testing.assert_array_equal(
                a.observe(u.x[48:64], u.y[48:64]), rows[t, 0, 5:7]
            )
            a = Memory.load(json.loads(json.dumps(a.state())))

    def test_one_read_cannot_choose_both(self):
        with self.assertRaises(RuntimeError):
            Agent(6).observe([0.0, 0.0], 1)
        a = Agent(13)
        a.choose(3, 0.2, 0.3)
        with self.assertRaises(RuntimeError):
            a.choose(2, 0.8, 0.2)
        with self.assertRaises(RuntimeError):
            a.state()
