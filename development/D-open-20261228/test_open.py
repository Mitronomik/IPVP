import json
import unittest
import numpy as np
from engine import Model, rng, Agent, simulate, workshop, commands, split, Policy
from d0 import world


class Tests(unittest.TestCase):
    def setUp(self):
        self.p, self.v, self.u = commands(999, 0)
        self.d = simulate(self.p, self.v, self.u[:, 0])

    def test_prototype(self):
        for law in [0, 1]:
            r = rng(5)
            p = r.uniform(-0.85, 0.85, (10, 2))
            v = r.uniform(-0.6, 0.6, (10, 2))
            a = r.uniform(-1, 1, (10, 6, 2))
            for x, y in zip(world(rng(5), 10, law, 6), simulate(p, v, a, switch=law)):
                np.testing.assert_allclose(x, y, atol=1e-14)

    def test_grow(self):
        m = Model(3, rng(5))
        x = self.d[0]
        old = m.forward(x)[0]
        for act in ["layer", "add3", "layer"] + ["add1"] * 30:
            m.mutate(act, rng(1))
            np.testing.assert_allclose(old, m.forward(x)[0], atol=1e-14)
        self.assertGreater(m.params, 512)
        m.mutate("pop", rng(1))
        m.mutate("trim", rng(1))
        m.mutate("rewire", rng(1))
        self.assertEqual(m.core.n, 35)
        self.assertEqual(m.loss(self.d), Model.load(m.serial()).loss(self.d))

    def test_gradient_and_budget(self):
        m = Model(3, rng(1))
        m.mutate("layer", rng(2))
        m.step(self.d)
        self.assertGreater(np.linalg.norm(m.layers[0][1]), 0)
        for w in [m.core.A, *m.layers[0]]:
            orig = w[0, 0]
            w[0, 0] = orig + 1e-6
            plus = m.loss(self.d)
            w[0, 0] = orig - 1e-6
            minus = m.loss(self.d)
            w[0, 0] = orig
            self.assertEqual(m.step(self.d), 24 * m.train_cost())
            self.assertAlmostEqual(
                (orig - w[0, 0]) / m.lr, (plus - minus) / 2e-6, places=7
            )

    def test_restart(self):
        a = Agent(50, "learned")

        def step(z):
            z.explore(self.p, self.u)
            return z.observe(split(self.d, 0, 16), split(self.d, 16))[0]

        for _ in range(3):
            step(a)
        b = Agent.restore(json.loads(json.dumps(a.state())))
        for _ in range(3):
            self.assertEqual(step(a), step(b))
            self.assertEqual(a.state(), b.state())

    def test_policy(self):
        p = Policy()
        x = np.ones(6)
        for _ in range(4):
            p.learn("add1", x, -0.4)
        self.assertEqual(p.choose(x, [0, 1], rng(5))[0], "keep")
        for _ in range(8):
            p.learn("add1", x, 0.5)
        self.assertEqual(p.choose(x, [0, 1], rng(5))[0], "add1")

    def test_world(self):
        d = simulate(self.p, self.v, self.u[:, 0], workshop(999, 50))
        self.assertTrue(np.all(np.isfinite(d[1])))
        self.assertFalse(np.allclose(d[1], self.d[1]))
        self.assertEqual(len(workshop(999, 500)), 500)


if __name__ == "__main__":
    unittest.main()
