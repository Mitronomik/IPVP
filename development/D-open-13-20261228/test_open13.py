import unittest
import json
import numpy as np
from agent13 import Graph, Developer, gradients, rng, forward_block
from lab13 import data, episode
from life13 import setup


def constant(answer=1):
    return dict(
        a=np.zeros((17, 2)),
        b=np.zeros(2),
        c=np.zeros((2, 2)),
        e=np.eye(2)[answer],
        mu=np.zeros(17),
        sd=np.ones(17),
    )


class Check(unittest.TestCase):
    def test_derivatives(self):
        r = rng(11)
        x, y = data(45, 3, 1, 16)
        h = r.normal(size=(16, 8))
        for kind, n in [(1, 5), (2, 9), (3, 8)]:
            w = r.normal(size=(n, 4))
            c = r.normal(size=(12, 2))
            grad, _ = gradients(kind, w, c, x, h, y)

            def loss():
                z = forward_block(kind, w, x, h)
                return np.mean((np.column_stack([h, z]) @ c - y) ** 2)

            for block, g in zip((w, c), grad):
                for i in np.ndindex(block.shape):
                    val = block[i]
                    block[i] = val + 1e-6
                    upper = loss()
                    block[i] = val - 1e-6
                    lower = loss()
                    block[i] = val
                    self.assertAlmostEqual((upper - lower) / 2e-6, g[i], places=5)

    def test_graph(self):
        x, y = data(37, 3, 0, 48)
        g = Graph().fit(x, y)
        s = g.state()
        m, _ = g.branch(3, x, y, rng(13))
        h, _ = m.branch(2, x, y, rng(14))
        self.assertEqual(g.state(), s)
        self.assertEqual(h.blocks[1][1].shape, (9, 4))
        self.assertEqual(h.shape()[:3], [12, 2, 1])
        self.assertFalse(np.array_equal(h.predict(x), h.predict(x, off=0)))
        self.assertFalse(
            np.array_equal(h.features(x)[:, -4:], h.features(x, off=0)[:, -4:])
        )
        self.assertEqual(
            h.state(), Graph.load(json.loads(json.dumps(h.state()))).state()
        )
        with self.assertRaises(ValueError):
            h.branch(1, x, y, rng(15))

    def test_pairs(self):
        rows, _ = episode(70, False)
        for i, j in [(0, 1), (2, 3)]:
            np.testing.assert_array_equal(rows[i][0][:13], rows[j][0][:13])
            np.testing.assert_array_equal(rows[i][1], rows[j][1])
        np.testing.assert_array_equal(rows[0][0][13:], rows[4][0][13:])
        self.assertNotEqual(rows[0][3], rows[4][3])

    def test_specific_veto(self):
        obj, _, _ = setup(25, 2, constant(0), "agent")
        obj.memory["gap"] = 1
        self.assertEqual(
            obj.options()[0], [i for i in range(4) if i != obj.memory["kind"]]
        )
        obj.memory["gap"] = -1
        self.assertEqual(obj.options()[0], list(range(4)))

    def test_resume(self):
        a, batches, _ = setup(83, 3, constant(), "agent")
        a.step(*batches[0])
        b = Developer.load(json.loads(json.dumps(a.state())), constant())
        for obj in (a, b):
            obj.step(*batches[1])
            self.assertEqual(len(obj.x), 96)
            with self.assertRaises(ValueError):
                obj.step(*batches[1])
        self.assertEqual(a.state(), b.state())

    def test_same_experience(self):
        for p in ("agent", "small", "large", "scheduled", "width_only", "ban"):
            a, chunks, _ = setup(55, 0, constant(), p)
            for u, v in chunks:
                a.step(u, v)
            x, y = data(55, 0, 1, 224)
            np.testing.assert_array_equal(a.x, x[:96])
            np.testing.assert_array_equal(a.y, y[:96])

    def test_no_future(self):
        a, chunks, exam = setup(64, 3, constant(), "agent")
        b, _, _ = setup(64, 3, constant(), "agent")
        exam[1][:] = 1000
        for obj in (a, b):
            obj.step(*chunks[0])
        self.assertEqual(a.state(), b.state())
