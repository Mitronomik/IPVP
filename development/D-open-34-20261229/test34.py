import json
import unittest
import numpy as np
from agent34 import JOBS, N, Sample, values, world, rng, describe, load
from trials30 import messages
from agent29 import Task
from memory34 import Memory


class Tests(unittest.TestCase):
    def test_limit_age_and_missing(self):
        a = Sample()
        for i in range(13):
            a.add(0, i == 0, False)
        self.assertEqual(a.rows, [12 * [0], []])
        a.add(-1, True, True)
        np.testing.assert_array_equal(
            a.feat(),
            [[1.0, 1 / 48, 1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]],
        )

    def test_order_and_value(self):
        with np.load(f"raw/life{JOBS[0]}.npz") as f:
            w = load(f, "search")
        a = Sample()
        a.rows = [[0, 1], [3, 2, 1, 1, 1, 0]]
        a.age = [20, 2]
        s = np.array([0.48, 0.41])
        val, now, info, q = values(w, a, s, "search", 0.25, 0.01)
        np.testing.assert_allclose(val, now + 3 * info)
        np.testing.assert_allclose(now, values(w, a, s, "myopic", 0.25, 0.01)[0])
        a.age.reverse()
        a.rows.reverse()
        np.testing.assert_allclose(val, values(w, a, s, "search", 0.25, 0.01)[0][::-1])

    def test_no_future_outcome(self):
        with np.load(f"raw/life{JOBS[0]}.npz") as f:
            w = load(f, "search")
        s = Sample()
        p = np.array([0.2, 0.25])
        before = s.vector()
        values(w, s, p, "search", 0.5, 0.1)
        np.testing.assert_array_equal(before, s.vector())

    def test_invalid_archive(self):
        d = Memory.saved().state()
        d["rows"][0] = [0] * 13
        with self.assertRaises(ValueError):
            Memory.load(d)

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
                int(z["contexts"][2, t]),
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
