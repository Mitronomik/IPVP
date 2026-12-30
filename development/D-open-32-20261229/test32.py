import json
import unittest
import numpy as np
from agent32 import JOBS, N, Review, world, rng
from learn32 import WIDTH, D, H
from trials32 import stop, control, both
from trials30 import messages
from agent29 import Task
from memory32 import Memory


def demo():
    def blank(d):
        return [np.zeros((d, 1)), np.zeros(1), np.zeros(1), np.zeros(1)]

    critic = blank(3)
    critic[-1][0] = 0.5
    actor = np.zeros(WIDTH)
    actor[-2] = 1.0
    actor[(D - 1) * H] = -1.0
    actor[(D + 1) * H + 1] = 1.0
    return Review(
        "review",
        blank(8),
        np.array([0.01, 0.35]),
        critic,
        np.zeros((N + 1, 121)),
        actor,
    )


DESC = (0, np.zeros(8), None)


class Tests(unittest.TestCase):
    def test_exact_cost_and_evidence(self):
        for errors, buy in [(0, True), (2, False)]:
            p = demo()
            calls = []

            def paid(j):
                calls.append(j)
                return 1

            event, _ = p.choose(DESC, 1.0, 5, paid, lambda j: errors, 3, stop)
            self.assertEqual(
                event, (0 if buy else -1, int(buy), 117 - 5 * buy, 0, 1, errors, 1, 0)
            )
            self.assertEqual(len(calls), int(buy))
            with self.assertRaises(RuntimeError):
                p.choose(DESC, 1.0, 1, None, None)
            p.observe([1.0, 0.0])
            self.assertEqual(p.history, [errors / 4] + [0.0] * buy)
            with self.assertRaises(RuntimeError):
                p.observe([0.0, 1.0])

    def test_no_access_on_shortage(self):
        p = demo()
        p.base.left = 5
        p.base.t = N - 1
        e, _ = p.choose(DESC, 1.0, 5, None, None, 1, stop)
        self.assertEqual(e[5], -1)
        p.observe([1.0, 0.0])
        self.assertFalse(p.history)
        with self.assertRaises(RuntimeError):
            p.choose(DESC, 1.0, 1, None, None)

    def test_agreement(self):
        p = demo()
        e, _ = p.choose(DESC, 1.0, 1, lambda j: 1, None, 1, both)
        self.assertEqual(e[:6], (0, 1, 119, 1, 1, -1))
        p.observe([0.0, 1.0])
        self.assertEqual(p.history, [1.0])

    def test_invalid_budget(self):
        d = Memory.saved().state()
        d["state"][1] = -1
        with self.assertRaises(ValueError):
            Memory.load(d)

    def test_snapshot_replay(self):
        m = Memory.saved()
        seed = JOBS[0]
        words = world(seed)[0]
        self.assertEqual(m.policy.base.t, 160)
        self.assertEqual(Memory.fresh(seed, words).policy.base.left, 120)
        with np.load(f"raw/life{seed}.npz") as f:
            z = dict(f)
        calls = []
        for t in range(m.policy.base.t, N):
            task = Task(seed, t, words)
            layout = z["layouts"][z["plan"][t]]
            rows = z["rows"][t]
            proposal, bad = control("R", t, *z["cuts"])
            response = z["cache"][t]

            def check(j, first, second):
                calls.append(j)
                return int(z["coin"][t] if bad else z["service"][t, j])

            def audit(j):
                truth, normal, coin = z["cal"][t]
                return int(((coin if bad else normal) != truth).sum())

            graph, info = m.select(
                task.x[:48],
                task.y[:48],
                lambda j: words[layout[j]],
                rows,
                z["price"][t],
                check,
                audit,
                1,
                proposal,
            )
            self.assertEqual(
                (info["channel"], info["answer"], info["left"]),
                tuple(z["events"][4, t, 0, :3]),
            )
            self.assertEqual(info["audit_errors"], z["events"][4, t, 0, 5])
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
            target = m.router.pending[0][z["target"][t]]
            x = task.x[48:64]
            observed = m.observe(x, task.y[48:], target.predict(x) + noise[:16])
            np.testing.assert_allclose(observed, response[:2], atol=1.0e-13)
            test = task.x[64:]
            self.assertAlmostEqual(
                np.mean((graph.predict(test) - target.predict(test)) ** 2),
                response[4 + info["answer"]],
            )
        self.assertEqual(len(calls), (z["events"][4, 160:, 0, 0] >= 0).sum())
        self.assertTrue(calls)
        self.assertEqual(
            Memory.load(json.loads(json.dumps(m.state()))).state(), m.state()
        )


if __name__ == "__main__":
    unittest.main()
