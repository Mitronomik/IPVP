import json
import unittest
import numpy as np
from agent31 import JOBS, N, Policy, PRIOR, world, describe, rng
from trials30 import messages
from trials31 import intervene, stop
from agent29 import Task
from memory31 import Memory


def demo(name="repair"):
    def blank(d):
        return [np.zeros((d, 1)), np.zeros(1), np.zeros(1), np.zeros(1)]

    critic = blank(3)
    critic[-1][0] = 0.5
    agent = Policy(
        name, blank(8), np.array([0.01, 0.35]), critic, np.zeros((N + 1, 121))
    )
    return agent


DESC = (0, np.zeros(8), None)


class Tests(unittest.TestCase):
    def test_feedback_drives_change(self):
        for loss, buy in [((1.0, 0.0), True), ((0.0, 1.0), False)]:
            p = demo()
            calls = []

            def paid(j):
                calls.append(j)
                return 1

            self.assertEqual(p.choose(DESC, 1.0, 1, paid, stop)[0][0], -1)
            self.assertFalse(calls)
            with self.assertRaises(RuntimeError):
                p.choose(DESC, 1.0, 1, paid)
            p.observe(loss)
            self.assertEqual(p.choose(DESC, 1.0, 1, paid, stop)[0][0] >= 0, buy)
            self.assertEqual(len(calls), int(buy))
            self.assertEqual(p.gate[1], PRIOR)
            self.assertEqual(p.left, 120 - int(buy))

    def test_no_counterfactual(self):
        p = demo("paid")
        for _ in range(10):
            p.choose(DESC, 1.0, 1, lambda j: self.fail(), stop)
            p.observe([1.0, 0.0])
        self.assertEqual(p.gate[0], PRIOR)

    def test_impossible_and_expiry(self):
        p = demo()
        p.gate[0] = 10.0
        p.t = N - 1
        p.left = 4
        with self.assertRaises(RuntimeError):
            p.observe([0.0, 1.0])
        with self.assertRaises(ValueError):
            p.choose(DESC, 1.0, 2, None)
        self.assertEqual(p.choose(DESC, 1.0, 5, None)[0], (-1, 0, 4, 0, 0))
        p.observe([0.0, 1.0])
        with self.assertRaises(RuntimeError):
            p.choose(DESC, 1.0, 1, None)

    def test_checkpoint_invalid(self):
        state = Memory.saved().state()
        state["left"] = -1
        with self.assertRaises(ValueError):
            Memory.load(state)

    def test_snapshot_replay(self):
        m = Memory.saved()
        seed = JOBS[0]
        words = world(seed)[0]
        self.assertEqual(m.policy.t, 160)
        self.assertEqual(Memory.fresh(seed, words).policy.left, 120)
        with np.load(f"raw/life{seed}.npz") as f:
            z = dict(f)
        calls = []
        for t in range(m.policy.t, N):
            task = Task(seed, t, words)
            layout = z["layouts"][z["plan"][t]]
            rows = z["rows"][t]
            field, channel = z["fields"][3, t], int(z["good"])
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
                intervene("R", t, int(z["cut"]), int(z["back"]), int(z["price"][t])),
            )
            self.assertEqual(
                (info["channel"], info["answer"], info["left"]),
                tuple(z["events"][3, t, 0, :3]),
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
        self.assertEqual(len(calls), (z["events"][3, 160:, 0, 0] >= 0).sum())
        self.assertTrue(calls)
        self.assertEqual(
            Memory.load(json.loads(json.dumps(m.state()))).state(), m.state()
        )


if __name__ == "__main__":
    unittest.main()
