import unittest
import numpy as np
from integrated10 import Agent, create, resize, output, refit
from lab10 import batch, fit, hidden, rng, draw
from active10 import path
from life10 import act, block, as_json


def stub(high=True):
    return dict(
        a=np.zeros((9, 48)),
        b=np.zeros(48),
        c=np.zeros((48, 1)),
        e=np.array([0.1 if high else -0.1]),
        mu=np.zeros(9),
        sd=np.ones(9),
    )


class Tests(unittest.TestCase):
    def test_twinning(self):
        z = batch(range(100, 109), "gap")
        w = batch(range(100, 109), "twin")
        for key in ("law", "test", "target", "menu", "reveal"):
            np.testing.assert_equal(z[key], w[key])
        self.assertTrue(np.all(np.linalg.matrix_rank(z["x"]) == 3))
        self.assertFalse((z["missing"] & w["missing"]).any())

    def test_no_peeking(self):
        z = batch(range(20, 25), "gap")
        s = stub()
        s["a"][:] = rng(4).normal(size=(9, 48))
        s["c"][:] = rng(5).normal(size=(48, 1))
        a = path(z, s, "learned", None)
        w = {k: v.copy() for k, v in z.items()}
        w["reveal"] *= -1
        w["target"] *= -1
        w["missing"][:] = False
        b = path(w, s, "learned", None)
        np.testing.assert_equal(a[1][:, 0], b[1][:, 0])
        np.testing.assert_equal(a[2][:, 0], b[2][:, 0])
        w["reveal"] = z["reveal"]
        np.testing.assert_equal(path(w, s, "learned", None)[1], a[1])

    def test_equivalence_and_shape(self):
        z = draw(25, "gap")
        m = create(32)
        refit(m, z["x"], z["y"])
        x = z["test"]
        y = output(m, x)
        np.testing.assert_allclose(y, hidden(x) @ fit(z["x"], z["y"]), atol=1e-12)
        resize(m, "add3", rng(7))
        self.assertEqual(m.core.n, 7)
        np.testing.assert_allclose(y, output(m, x), atol=1e-12)
        resize(m, "trim", rng(8))
        self.assertEqual(m.core.n, 6)
        np.testing.assert_allclose(y, output(m, x), atol=1e-12)

    def test_protocol(self):
        a = Agent(1, stub())
        z = draw(123, "gap")
        a.begin(z["x"], z["y"], z["menu"])
        j = a.request()
        with self.assertRaises(RuntimeError):
            a.receive((j + 1) % 12, z["reveal"][j])
        with self.assertRaises(RuntimeError):
            a.close()
        a.receive(j, z["reveal"][j])
        with self.assertRaises(RuntimeError):
            a.receive(j, z["reveal"][j])
        b = Agent(1, stub(False))
        act(b, z)
        self.assertEqual(len(b.queries), 0)

    def test_resume_and_budget(self):
        import json

        a = Agent(4, stub(), capacity=7, memory=56)
        for t in range(3):
            act(a, block(4, "curved_gap", t))
        b = Agent.load(json.loads(as_json(a.state())), stub())
        z = block(4, "curved_gap", 3)
        self.assertEqual(act(a, z), act(b, z))
        self.assertEqual(as_json(a.state()), as_json(b.state()))
        self.assertEqual(len(a.x), 56)
        self.assertTrue(a.model.core.n <= 7)
        self.assertEqual(len(set(a.queries)), 3)
