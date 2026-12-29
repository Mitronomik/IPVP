import json
import unittest
import numpy as np
from agent30 import JOBS, N, rng, world, describe, likelihood, Strategy, sigmoid
from trials30 import messages
from agent29 import Task
from memory30 import Memory


class Tests(unittest.TestCase):
    def test_matched_provenance(self):
        for o in (0, 1):
            a = messages(rng(77, o), 1, (3, 5), o)
            b = a[:, [0, 2, 1]]
            np.testing.assert_array_equal(a[:, 0], b[:, 0])
            np.testing.assert_array_equal(describe(a)[2], [3, 5])
            np.testing.assert_array_equal(describe(b)[2], [5, 3])
            np.testing.assert_allclose(likelihood(describe(a)[2]), [0.5, 1 / 82])
            self.assertFalse(np.array_equal(describe(a)[1], describe(b)[1]))

    def test_no_id_leak(self):
        a = messages(rng(999, 5), 0, (3, 4))
        b = a[::-1].copy()
        b[:, 1:] = 15 - 2 * b[:, 1:]
        for x, y in zip(describe(a), describe(b)):
            np.testing.assert_array_equal(x, y)

    def test_paid_and_update(self):
        w = [np.zeros((8, 1)), np.zeros(1), np.zeros(1), np.zeros(1)]
        bundle = (w, np.array([-2.0, 0.0]), np.zeros((321, 121)))
        a = Strategy("online", bundle, 0.0)
        x = describe(messages(rng(33, 7), 0, (3, 5)))
        called = []

        def check(j):
            called.append(j)
            return 0

        a.left = 1
        self.assertEqual(a.choose(x, 1.0, 1, check)[0], (0, 0, 0))
        with self.assertRaises(RuntimeError):
            a.choose(x, 1.0, 1, check)
        a.observe((0.1, 0.0))
        self.assertGreater(a.q[0], -2.0)
        self.assertEqual(a.q[1], 0.0)
        self.assertGreater(a.estimate(x[1], x[2]), 0.5)
        self.assertEqual(a.choose(x, 1.0, 1, check)[0][0], -1)
        self.assertEqual(called, [0])
        self.assertLess(sigmoid(-2.0), sigmoid(a.q[0]))

    def test_snapshot_replay(self):
        m = Memory.saved()
        seed = JOBS[0]
        words = world(seed)[0]
        self.assertEqual(m.policy.t, 64)
        self.assertEqual(Memory.fresh(seed, words).policy.left, 120)
        with np.load(f"raw/life{seed}.npz") as f:
            z = dict(f)
        calls = []
        for t in range(m.policy.t, N):
            task = Task(seed, t, words)
            layout = z["layouts"][z["plan"][t]]
            rows = z["rows"][t]
            field, channel = z["states"][3, t]
            response = z["cache"][t, field]
            majority = describe(rows)[0]

            def check(j, first, second):
                calls.append(j)
                if j == channel:
                    return int(response[3] < response[2])
                return int(majority ^ (z["coin"][t] < 1 / 3))

            graph, info = m.select(
                task.x[:48],
                task.y[:48],
                lambda j: words[layout[j]],
                rows,
                z["price"][t],
                check,
            )
            self.assertEqual(
                (info["channel"], info["answer"], info["left"]),
                tuple(z["events"][3, t, 0]),
            )
            with self.assertRaises(RuntimeError):
                m.state()
            r = rng(seed, 303, t)
            ma = int(r.integers(2))
            counts = r.choice([3, 4, 5], 2, p=[0.4, 0.2, 0.4])
            messages(r, ma, counts)
            messages(r, ma, counts, 1)
            r.choice((1, 5, 20))
            r.random()
            noise = r.normal(0, 0.06, (20, 2))
            target = m.router.pending[0][z["target"][t, field]]
            x = task.x[48:64]
            observed = m.observe(x, task.y[48:], target.predict(x) + noise[:16])
            np.testing.assert_allclose(observed, response[:2], atol=1.0e-13)
            test = task.x[64:]
            self.assertAlmostEqual(
                np.mean((graph.predict(test) - target.predict(test)) ** 2),
                response[4 + info["answer"]],
            )
        self.assertEqual(len(calls), (z["events"][3, 64:, 0, 0] >= 0).sum())
        self.assertTrue(calls)
        self.assertEqual(
            Memory.load(json.loads(json.dumps(m.state()))).state(), m.state()
        )


if __name__ == "__main__":
    unittest.main()
