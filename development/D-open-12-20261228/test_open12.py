import unittest
import json
from copy import deepcopy
import numpy as np
from agent12 import Adaptive, gradients, refit
from lab12 import episode, pack, stream, loss, MODES
from world11 import world, setup
from life12 import prior


def constant(n, j, d=20):
    return dict(
        a=np.zeros((d, 2)),
        b=np.zeros(2),
        c=np.zeros((2, n)),
        e=np.eye(n)[j],
        mu=np.zeros(d),
        sd=np.ones(d),
    )


class Checks(unittest.TestCase):
    def test_derivatives(self):
        a, p, _, _ = episode(44, "curved")
        m = p.models[1]
        grad, _ = gradients(m, a.x, a.y)
        for block, g in zip((m.core.A[-3:], m.core.b[-3:], m.core.C), grad):
            for idx in np.ndindex(block.shape):
                val = block[idx]
                block[idx] = val + 1e-6
                plus = loss(m, a.x, a.y)
                block[idx] = val - 1e-6
                minus = loss(m, a.x, a.y)
                block[idx] = val
                self.assertAlmostEqual(g[idx], (plus - minus) / 2e-6, places=7)

    def test_protected(self):
        a, p, _, _ = episode(48, "mixed")
        for model in p.models[1:]:
            np.testing.assert_array_equal(model.core.A[:4], a.model.core.A)
            self.assertEqual(model.core.n, 7)
        self.assertFalse(np.array_equal(p.models[1].core.A, p.models[2].core.A))

    def test_rollback(self):
        a, p, (u, v), _ = episode(50, "mixed")
        x, y = a.x.copy(), a.y.copy()
        p.commit(a, u, v, 0)
        ref = deepcopy(p.saved)
        refit(ref, np.vstack([x, u]), np.vstack([y, v]))
        np.testing.assert_array_equal(pack(ref), pack(a.model))
        self.assertEqual(a.model.core.n, 4)
        self.assertEqual(len(a.x), 80)

    def test_subspace(self):
        x = world(45, "mixed")[0]
        u, _ = stream(45, "biased", 0)
        self.assertEqual(np.linalg.matrix_rank(np.vstack([x, u])), 3)
        self.assertEqual(np.linalg.matrix_rank(stream(45, "mixed", 0)[0]), 4)

    def test_laws(self):
        from world11 import rng, response

        for mode in MODES[:-1]:
            x, y = stream(44, mode, 1, clean=True)
            w = rng(44, 113).normal(0, 0.6, (4, 2))
            expected = response(x, w, mode in ("mixed", "curved"))
            if "novel" in mode:
                expected += 0.8 * np.stack(
                    [
                        np.sin(5 * x[:, 1] * x[:, 3]),
                        np.tanh(5 * (x[:, 0] ** 2 - x[:, 2] ** 2)),
                    ],
                    1,
                )
            np.testing.assert_array_equal(y, expected)

    def test_resume_and_budget(self):
        sample, _ = prior(710001)
        policy = constant(4, 3, 13)
        policy["e"] *= 30
        nets = [constant(2, 1), constant(3, 2)]
        a, answers, _ = setup(52, "curved", sample, policy)
        obj = Adaptive(a, nets)

        def advance(z):
            z.step(answers.__getitem__, lambda k: stream(52, "curved", k))

        advance(obj)
        other = Adaptive.restore(
            json.loads(json.dumps(obj.state())), sample, policy, nets
        )
        for z in (obj, other):
            advance(z)
            advance(z)
            self.assertEqual(len(z.agent.x), 112)
            self.assertEqual(z.agent.model.core.n, 13)
            with self.assertRaises(RuntimeError):
                advance(z)
        self.assertEqual(obj.state(), other.state())

    def test_no_review_before_growth(self):
        sample, _ = prior(730001)
        a, _, _ = setup(43, "stable", sample, constant(4, 0, 13))
        obj = Adaptive(a, None)
        self.assertIsNone(obj.step(None, None))
        self.assertTrue(a.done)

    def test_identical_first_choice(self):
        sample, policy = prior(710001)
        a, answers, _ = setup(43, "mixed", sample, policy)
        b = deepcopy(a)
        choice, _ = a.step(answers.__getitem__)
        obj = Adaptive(b, [constant(2, 1), constant(3, 0)])
        obj.step(answers.__getitem__, lambda k: stream(43, "mixed", k))
        self.assertEqual(choice, obj.log[0]["action"])
