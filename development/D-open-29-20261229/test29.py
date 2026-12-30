import json
import unittest
import numpy as np
from agent29 import JOBS, UNIT, Controller, Task, world, bellman, unrelated
from memory29 import Memory
from trials29 import sample


class Tests(unittest.TestCase):
    def test_dynamic_program(self):
        gains = np.array([0.01, 0.04, 0.06, 0.025, 0])
        prices = np.array([1, 5, 20, 1, 1])
        table = bellman(gains, prices, 7, 23)
        exact = np.zeros_like(table)
        for t in range(1, len(table)):
            for b in range(24):
                keep = exact[t - 1, b]
                exact[t, b] = np.mean(
                    [
                        max(keep, exact[t - 1, b - p] + x - UNIT * p)
                        if b >= p
                        else keep
                        for x, p in zip(gains, prices)
                    ]
                )
        np.testing.assert_allclose(table, exact, atol=1e-14)

    def test_wait_for_value(self):
        weights = [
            np.zeros((10, 1)),
            np.zeros(1),
            np.zeros((1, 2)),
            np.array([0.0, 0.05]),
        ]
        c = Controller(weights, bellman(np.array([0.2]), np.array([1])), [0.5, 0.5])
        c.left = 1
        args = ([0.0, 0.0], 0.0, 0.98, 0, 1)

        def fail():
            self.fail("unpaid call")

        self.assertEqual(c.choose(*args, fail)[0], 0)
        with self.assertRaises(RuntimeError):
            c.choose(*args, fail)
        c.observe([0.0, 0.0])
        c.t = 319
        self.assertEqual(c.choose(*args, lambda: (0.2, 0.0))[:3], (1, 1, 0))
        c.observe([0.1, 0.0])
        self.assertGreater(c.trust[0], 0.5)
        with self.assertRaises(RuntimeError):
            c.choose(*args, fail)

    def test_twins(self):
        with np.load(f"raw/life{JOBS[0]}.npz") as f:
            a, b = f["twins"][:, 1], f["twins"][:, 2]
            np.testing.assert_array_equal(a[:, :4], b[:, :4])
            np.testing.assert_array_equal(a[:, 8], b[:, 9])
            np.testing.assert_array_equal(
                f["paired"][:, 1, :, 0], f["paired"][:, 2, :, 0]
            )

    def test_public_replay(self):
        seed = JOBS[0]
        words = world(seed)[0]
        m = Memory.saved()
        self.assertEqual(m.control.t, 64)
        self.assertEqual(Memory.fresh(seed, words).control.left, 120)
        with np.load(f"raw/life{seed}.npz") as f:
            z = dict(f)
        calls = []
        for t in range(64, 320):
            task = Task(seed, t, words)
            o = z["offers"][t]
            layout = z["layouts"][z["plan"][t]]
            k, scale, sign = z["design"][0, t]
            order, _, noise, _ = sample(seed, t, (None, None, None))
            active = np.zeros(48, bool)
            active[order[: int(k)]] = True
            from agent29 import fit_record, fresh
            from memory29 import candidates

            g = [
                fit_record(words[layout[j]], task.x[:48], task.y[:48])
                for j in z["rows"][t, :2]
            ]
            x, y = fresh(seed, t, words, task)
            allx = np.vstack([task.x, x])
            y = candidates(g, allx, scale)[int(sign)]
            y[:48] = candidates(g, allx[:48], scale, active)[int(sign)]

            def check(pair):
                calls.append(t)
                if z["good"] != o[0]:
                    return unrelated(z["bank"], o)
                return ((pair(x) - y[192:] - noise[192:]) ** 2).mean((1, 2))

            pred, info = m.select(
                task.x[:48],
                task.y[:48],
                lambda j: words[layout[j]],
                active,
                y[:48] + noise[:48],
                scale,
                *o[:2],
                check,
            )
            self.assertEqual(info["move"], tuple(z["rows"][t]))
            self.assertEqual(
                (info["paid"], info["second"], info["left"]),
                tuple(z["events"][0, t, 0]),
            )
            with self.assertRaises(RuntimeError):
                m.state()
            clean = np.mean((pred(task.x[64:]) - y[64:192]) ** 2)
            self.assertAlmostEqual(clean, z["data"][0, t, 8 + info["second"]])
            m.observe(task.x[48:64], task.y[48:], y[48:64] + noise[48:64])
        self.assertTrue(calls)
        self.assertEqual(len(calls), z["events"][0, 64:, 0, 0].sum())
        self.assertEqual(
            Memory.load(json.loads(json.dumps(m.state()))).state(), m.state()
        )


if __name__ == "__main__":
    unittest.main()
