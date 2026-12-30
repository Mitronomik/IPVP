import json
from pathlib import Path
import unittest
import numpy as np
from agent28 import JOBS, Policy, D, H, UNIT, world, Task, inputs
from memory28 import Memory
from measure28 import auc, calibration, matched
from trials28 import fresh, unrelated


class Tests(unittest.TestCase):
    def test_strict_price_and_debit(self):
        net = [np.zeros((D, H)), np.zeros(H), np.zeros((H, 2)), np.array([0.0, 0.05])]
        p = Policy(net, left=1)
        f = np.zeros(D - 1)

        def unavailable():
            self.fail("unpaid read")

        self.assertFalse(p.choose(f, 0, 20, unavailable)[1])
        self.assertEqual(p.choose(f, 1, 1, lambda: (0.2, 0.1))[:2], (1, True))
        self.assertEqual(p.left, 0)
        self.assertFalse(p.choose(f, 0, 1, unavailable)[1])
        p = Policy(net)
        self.assertEqual(p.choose(f, 0, 5, unavailable)[1], False)
        self.assertEqual(p.choose(f, 1, 1, lambda: (0.1, 0.1))[0], 0)
        self.assertEqual(UNIT, 0.002)

    def test_mask(self):
        x = np.ones((4, 21))
        ch = np.array([0, 1, 1, 0])
        f = inputs(x, ch, True)
        np.testing.assert_array_equal(f[:, :21], np.zeros_like(x))
        np.testing.assert_array_equal(f[:, 21], 2 * ch - 1)

    def test_auc(self):
        y = np.array([True, False, True, False])
        self.assertEqual(auc(y, y.astype(float)), 1.0)
        self.assertEqual(auc(y, np.zeros(4)), 0.5)
        self.assertEqual(auc(y, np.array([1.0, 0.0, 0.0, 1.0])), 0.5)
        self.assertEqual(calibration(y, y.astype(float)), 0.0)

    def test_cost_match(self):
        o = np.array([[0, 1], [0, 1], [0, 5], [1, 1]])
        p = matched(o, np.array([[1, 0, 0, 1]]))
        np.testing.assert_array_equal(p, np.array([[0.5, 0.5, 0, 1]]))

    def test_real_checkpoint(self):
        m = Memory.saved()
        seed = JOBS[0]
        words, c, layouts, h, L, w = world(seed)
        with np.load(Path(__file__).with_name("raw") / f"life{seed}.npz") as f:
            z = dict(f)
        calls = []
        for t in range(m.agent.t, c[2]):
            pos = int(z["obs"][t, 0])
            task = Task(seed, pos, words)
            o = z["offers"][t]
            layout = layouts[w[0, t]]

            def service(*graphs):
                calls.append(t)
                if o[0] != z["good"]:
                    return unrelated(z["bank"], o)
                x, y = fresh(seed, pos, words, task)
                return [np.mean((g.predict(x) - y) ** 2) for g in graphs]

            g, info = m.select(
                task.x[:48],
                task.y[:48],
                lambda j: words[layout[j]],
                *o[:2],
                service,
                position=pos,
            )
            self.assertEqual(info["move"], tuple(z["rows"][0, t, 0]))
            self.assertEqual(
                (info["paid"], info["second"]), tuple(z["events"][0, t, 0])
            )
            j = layout[info["move"][info["second"]]]
            self.assertAlmostEqual(
                np.mean((g.predict(task.x[64:]) - task.target[64:]) ** 2),
                z["ledger"][t, j, 1],
            )
            with self.assertRaises(RuntimeError):
                m.state()
            m.observe(task.x[48:64], task.y[48:])
        self.assertTrue(calls)
        self.assertEqual(len(calls), z["events"][0, c[1] : c[2], 0, 0].sum())
        self.assertEqual(
            Memory.load(json.loads(json.dumps(m.state()))).state(), m.state()
        )
        self.assertEqual(Memory.fresh(seed, words).policy.left, 120)
