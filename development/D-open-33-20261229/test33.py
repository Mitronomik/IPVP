import json
import unittest
import numpy as np
from agent33 import JOBS, N, Review, Verifier, History, world, rng, describe
from trials30 import messages
from agent29 import Task
from memory33 import Memory


def demo():
    def blank(d):
        return [np.zeros((d, 1)), np.zeros(1), np.zeros(1), np.zeros(1)]

    net = blank(8)
    net[3][0] = -6
    base = Review(
        "review",
        net,
        np.array([0.01, 0.35]),
        blank(3),
        np.zeros((N + 1, 121)),
        np.zeros(154),
    )
    verify = [np.zeros((14, 1)), np.zeros(1), np.zeros((1, 2)), np.array([2.0, -2.0])]
    return Verifier("verify", base, verify)


class Tests(unittest.TestCase):
    def test_paid_override_only_once(self):
        a = demo()
        a.base.base.left = 1
        calls = []

        def check(j):
            calls.append(j)
            return 1

        desc = (0, np.zeros(8), None)
        ev, _ = a.choose(desc, 1, 1.0, check, None, 1)
        self.assertEqual(ev, (-1, 1, 0, 0, 0, -1, 1, 1))
        with self.assertRaises(RuntimeError):
            a.choose(desc, 0, 1.0, check, None, 1)
        a.observe([1.0, 0.0])
        self.assertGreater(a.memory.s[1, 1, 0], 0)
        self.assertEqual(a.memory.s[1, 0, 0], 0)
        self.assertEqual(
            a.choose(desc, 0, 1.0, None, None, 0)[0], (-1, 0, 0, 0, 0, -1, -1, 0)
        )
        self.assertEqual(calls, [1])

    def test_history(self):
        m = History()
        past = m.err[0].copy()
        m.update(1, 1, -1, 0)
        self.assertEqual(m.s[:, :, 0].sum(), 0)
        np.testing.assert_array_equal(m.err[0], past)
        self.assertGreater(m.err[1, 0], m.err[0, 0])
        m.update(1, 1, 0, 0)
        self.assertGreater(m.s[1, 0, 1], 0)
        np.testing.assert_array_equal(
            m.features(1, True)[:, 2:], History().features(1)[:, 2:]
        )

    def test_stable_and_fault(self):
        with np.load(f"raw/life{JOBS[0]}.npz") as z:
            r = int(z["role"])
            self.assertTrue(
                (z["tapes"][1, :, r + 1] == (z["target"] ^ (z["fresh"] < 0.25))).all()
            )
            self.assertTrue((z["tapes"][1, :, 2 - r] == z["tapes"][1, :, 0]).all())
            self.assertTrue((z["tapes"][5, :, :1] == z["tapes"][5, :, 1:3]).all())
            self.assertTrue(
                (z["events"][:, :, :, 6][z["events"][:, :, :, 7] == 0] == -1).all()
            )

    def test_invalid_budget(self):
        d = Memory.saved().state()
        d["parent"]["state"][1] = -1
        with self.assertRaises(ValueError):
            Memory.load(d)

    def test_live_continuation(self):
        m = Memory.saved()
        seed = JOBS[0]
        words = world(seed)[0]
        self.assertEqual(m.policy.base.base.t, 144)
        self.assertEqual(Memory.fresh(seed, words).policy.base.base.left, 120)
        with np.load(f"raw/life{seed}.npz") as f:
            z = dict(f)
        calls = []
        for t in range(144, N):
            task = Task(seed, t, words)
            layout = z["layouts"][z["plan"][t]]
            rows = z["rows"][t].copy()
            tape = z["tapes"][2, t]
            rows[:, 0] ^= tape[0]
            self.assertEqual(describe(rows)[0], tape[0])

            def check(j, g0, g1):
                calls.append(j)
                return int(tape[1 + j])

            graph, info = m.select(
                task.x[:48],
                task.y[:48],
                lambda j: words[layout[j]],
                rows,
                int(z["ctx"][t]),
                check,
                lambda j: int(tape[3 + j]),
                int(z["tie"][t]),
            )
            rec = z["events"][2, t, 0]
            self.assertEqual(
                (info["channel"], info["answer"], info["left"], info["extra"]),
                (max(rec[0], rec[6]), rec[1], rec[2], rec[6]),
            )
            with self.assertRaises(RuntimeError):
                m.state()
            r = rng(seed, 333, t)
            r.integers(2, size=3)
            r.random(3)
            messages(r, 0, (5, 5))
            noise = r.normal(0, 0.06, (16, 2))
            target = m.parent.router.pending[0][z["target"][t]]
            x = task.x[48:64]
            loss = m.observe(x, task.y[48:], target.predict(x) + noise)
            np.testing.assert_allclose(loss, z["cache"][t, :2], atol=1.0e-13)
            test = task.x[64:]
            self.assertAlmostEqual(
                np.mean((graph.predict(test) - target.predict(test)) ** 2),
                z["cache"][t, 2 + info["answer"]],
            )
        self.assertTrue(calls)
        self.assertEqual(
            Memory.load(json.loads(json.dumps(m.state()))).state(), m.state()
        )


if __name__ == "__main__":
    unittest.main()
