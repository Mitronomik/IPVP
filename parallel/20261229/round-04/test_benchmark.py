"""Independent enumeration, symmetry and sanity checks for the temporal benchmark."""
import itertools
from math import prod
import unittest
import numpy as np
from recheck import posterior


def enumerate_paths(history):
    total = np.zeros(4)
    for a, b in itertools.product(range(4), repeat=2):
        for start in ([12] if a == b else range(6, 11)):
            weight = 1/8 if a == b else 1/120
            path = [a]*start + [b]*(12-start)
            probabilities = [.8 if x % 4 == s else .03 for s, x in zip(path, history)]
            total[b] += weight*prod(p if x >= 4 else 1-p for p, x in zip(probabilities, history))
    return total / total.sum()


class Benchmark(unittest.TestCase):
    def test_explicit_mixture(self):
        h = np.random.default_rng(411).integers(0, 8, size=(128, 12))
        truth = np.stack([enumerate_paths(row) for row in h])
        np.testing.assert_allclose(posterior(h), truth, rtol=2e-13, atol=1e-14)

    def test_rotation(self):
        h = np.random.default_rng(443).integers(0, 8, size=(67, 12))
        shifted = h//4*4 + (h+1)%4
        np.testing.assert_allclose(posterior(shifted), np.roll(posterior(h), 1, axis=1))

    def test_persistent_hit(self):
        p = posterior(np.full((1, 12), 7))[0]
        self.assertAlmostEqual(p.sum(), 1)
        self.assertGreater(p[3], .99)


if __name__ == '__main__':
    unittest.main()
