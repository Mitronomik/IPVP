"""Synthetic tests of menu constraints, common paths and one-step interventions."""
import unittest
import numpy as np
import audit26
from route26 import PANELS, MODES, WORLDS, analyze, validate, weighted, paired, adjust, forks


def toy(panel):
    base, s = PANELS[panel]
    seeds = np.array([(seed, i) for seed in range(base, base+4) for i in range(32)])
    shape = 128, 12, 8
    zero = np.zeros(shape, int)
    fault = zero.copy()
    for j in range(2, 12):
        fault[:, j, s:5] = [1, 2, 3, 1, 2][j//2-1]
        fault[:, j, 6:] = [1, 2, 3, 2, 1][j//2-1]
    old = (fault == 1).astype(int)
    cause = ((fault == 1) | (fault == 3)).astype(int)
    sensor = (fault != 0).astype(int)
    answer = np.stack([sensor, old, cause], axis=-1)
    check = np.zeros(shape+(14,), int)
    check[..., 12] = check[..., 0] = check[..., 1] = 2*sensor
    check[..., 3] = 2
    check[..., 4] = 1
    check[..., 5] = 2 - np.arange(8)%2
    route = np.ones_like(check)
    route[..., 8] = 0
    a = route.copy()
    J = .0012 + np.zeros_like(check, float)
    J[:, :, 0] += .00025 * (a[:, :, 0] != 0)
    post = np.full(shape+(4,), .25)
    fork = np.repeat(J[..., :1], 3, axis=-1)
    offers = np.broadcast_to(np.array([2,0]), shape+(2,)).copy()
    scores = (np.arange(3) != check[..., :1]).astype(float)
    return dict(offers=offers, missing=zero+1, fork_J=fork, post=post, scores=scores,
                fork_post=np.repeat(post[...,None,:],3,axis=-2),
                fork_verdict=np.zeros(shape+(3,),int), width=3+3*(seeds[:, 1]%2), seeds=seeds, modes=np.array(MODES), worlds=np.array(WORLDS),
                loc=zero, target=zero, cue=zero, old=old, base=zero, other=zero+1, sensor=sensor,
                cause=cause, fault=fault, answer=answer, check=check, route=route, action=a, J=J,
                verdict=np.zeros_like(check), pre=np.full(shape+(4,), .25),
                alarm=np.zeros(shape+(2,)), sigma=np.zeros(shape+(3,)), loss=np.zeros(shape+(9,)))


def example():
    d = toy("test")
    # At t=6 in all copies, Full buys a missing option at the same score
    # as a visible option. The smallest index wins. Closed compares 1,2.
    d["offers"][:, :, 6] = [2, 1]
    d["missing"][:, :, 6] = 0
    d["scores"][:, :, 6] = 0.
    d["check"][:, :, 6, 0] = 0
    d["check"][:, :, 6, 12] = 1
    d["fork_J"][:, :, 6, 1:] += .003
    return d


class TestRoute(unittest.TestCase):
    def test_constant(self):
        for panel in PANELS:
            d = toy(panel)
            summary, raw = analyze(d, panel)
            self.assertTrue((raw["selective"] == 0).all())
            self.assertFalse(summary["primary"])
            self.assertEqual(audit26.verify(summary, raw, d, panel), (False, False))

    def test_offers_and_ties(self):
        d = example()
        summary, a = analyze(d, "test")
        np.testing.assert_array_equal(a["restricted"][:, :, 6], 1)
        np.testing.assert_allclose(a["selective"], 6/49)
        np.testing.assert_allclose(a["local"], .003/7)
        self.assertFalse(summary["main"]["closed"]["passed"])
        self.assertTrue(summary["main"]["local"]["passed"])
        d["offers"][:] = d["offers"][..., ::-1].copy()
        np.testing.assert_array_equal(forks(d)["restricted"], a["restricted"])

    def test_harm(self):
        d = example()
        d["fork_J"][:, :, 6, 1:] -= .0031
        summary, raw = analyze(d, "test")
        self.assertEqual(summary["counts"]["harm"], 128*12)
        self.assertTrue((raw["selective"] == 0).all())
        self.assertTrue((raw["local"] < 0).all())

    def test_tampering(self):
        for key, index, value in (("check", (3, 5, 6, 12), 0),
                                  ("fork_J", (0, 0, 6, 0), 0.),
                                  ("offers", (0, 4, 6, 0), 1)):
            d = example()
            d[key][index] = value
            with self.assertRaises(AssertionError):
                forks(d)
            with self.assertRaises(AssertionError):
                audit26.reconstruct(d, "test")
    def test_copied_previews_cannot_disagree(self):
        for world, t in ((4, 1), (8, 6), (11, 6)):
            d = toy("test")
            d["check"][0, world, t, 0] = 1
            with self.assertRaises(AssertionError):
                validate(d, "test")
            with self.assertRaises(AssertionError):
                audit26.replay(d, 1)

    def test_charges(self):
        d = toy("test")
        d["J"][10, 4, 7, 0] -= .0006
        with self.assertRaises(AssertionError):
            validate(d, "test")
        with self.assertRaises(AssertionError):
            audit26.replay(d, 1)

    def test_weights(self):
        J = np.zeros((1, 12, 8, 1))
        J[:, 8:, :6] = 1.  # Shared histories have no additional weight.
        J[:, 2, 5] = 6.
        J[:, 11, 6] = 10.
        self.assertAlmostEqual(float(weighted(J, 1)[0, 0]), 2/7)
        self.assertAlmostEqual(float(weighted(J, 2)[0, 0]), 2/6)

    def test_modified_summary(self):
        d = toy("test")
        summary, raw = analyze(d, "test")
        summary["main"]["selective"]["passed"] = True
        with self.assertRaises(AssertionError):
            audit26.verify(summary, raw, d, "test")
    def test_statistics(self):
        ids = np.repeat(np.arange(4), 32)
        positive = paired(np.ones(128), ids)
        zero = paired(np.zeros(128), ids)
        mixed = paired(np.repeat([.7, .8, -.01, -.02], 32), ids)
        self.assertFalse(adjust(dict(first=positive, second=zero, third=mixed)))
        self.assertTrue(positive["passed"])
        self.assertEqual(zero["holm"], 1.)
        self.assertLess(mixed["holm"], .05)
        self.assertFalse(mixed["passed"])
        rows = [dict(p=p, low=1., series=[1.]*4) for p in (.03, .025, .04)]
        adjust(dict(enumerate(rows)))
        np.testing.assert_allclose([r["holm"] for r in rows], [.075]*3)


if __name__ == "__main__":
    unittest.main()
