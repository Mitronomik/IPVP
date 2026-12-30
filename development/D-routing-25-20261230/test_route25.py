"""Synthetic tests for preregistered routing and independent replay."""
import unittest
import numpy as np
import audit25
from route25 import PANELS, MODES, WORLDS, analyze, validate, weighted, paired, adjust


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
    check = np.zeros(shape+(12,), int)
    check[..., 0] = check[..., 1] = 2*sensor
    check[..., 3] = 2
    check[..., 4] = 1
    check[..., 5] = 2 - np.arange(8)%2
    route = np.ones_like(check)
    route[..., 8] = 0
    a = route.copy()
    J = .0012 + np.zeros_like(check, float)
    J[:, :, 0] += .00025 * (a[:, :, 0] != 0)
    return dict(width=3+3*(seeds[:, 1]%2), seeds=seeds, modes=np.array(MODES), worlds=np.array(WORLDS),
                loc=zero, target=zero, cue=zero, old=old, base=zero, other=zero+1, sensor=sensor,
                cause=cause, fault=fault, answer=answer, check=check, route=route, action=a, J=J,
                verdict=np.zeros_like(check), pre=np.full(shape+(4,), .25),
                alarm=np.zeros(shape+(2,)), sigma=np.zeros(shape+(3,)), loss=np.zeros(shape+(9,)))


class TestRoute(unittest.TestCase):
    def test_conflict_sensitive_without_savings(self):
        for panel in PANELS:
            d = toy(panel)
            summary, raw = analyze(d, panel)
            self.assertTrue(summary["main"]["response"]["passed"])
            self.assertEqual(summary["counts"]["pairs"], 256)
            self.assertTrue((raw["response"] == 1).all())
            self.assertTrue((raw["majority"] == .5).all())
            self.assertEqual(audit25.verify(summary, raw, d, panel), (False, False))

    def test_always_independent_is_not_selective(self):
        d = toy("test")
        d["check"][..., 0] = 2
        summary, raw = analyze(d, "test")
        self.assertTrue((raw["response"] == 0).all())
        self.assertTrue((raw["majority"] == .5).all())
        self.assertFalse(summary["primary"])

    def test_zero_eligible_pairs(self):
        d = toy("confirm")
        d["sensor"][:] = 0
        d["check"][..., :2] = 0
        summary, raw = analyze(d, "confirm")
        self.assertEqual(summary["counts"]["pairs"], 0)
        self.assertEqual(summary["main"]["response"]["p"], 1.)
        self.assertEqual(raw["majority"].shape, (128,))

    def test_copied_previews_cannot_disagree(self):
        for world, t in ((4, 1), (8, 6), (11, 6)):
            d = toy("test")
            d["check"][0, world, t, 0] = 1
            with self.assertRaises(AssertionError):
                validate(d, "test")
            with self.assertRaises(AssertionError):
                audit25.replay(d, 1)

    def test_charges(self):
        d = toy("test")
        d["J"][10, 4, 7, 0] -= .0006
        with self.assertRaises(AssertionError):
            validate(d, "test")
        with self.assertRaises(AssertionError):
            audit25.replay(d, 1)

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
        summary["main"]["response"]["passed"] = False
        with self.assertRaises(AssertionError):
            audit25.verify(summary, raw, d, "test")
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
