from itertools import combinations
from unittest import TestCase
import numpy as np
import route5 as r
from score05 import match


class Selective(TestCase):
    def test_equal_budget(self):
        cost = np.array([[[[2, 5, 6], [3, 6, 8], [5, 8, 8], [4, 7, 9], [1, 4, 6]]]])
        mse = np.array([[[[1., 3., 1.], [6., 1., 1.], [5., 4., 1.],
                           [5., 3., 1.], [0., 1., 2.]]]])
        kind = np.array([[[1, 1, 1, 1, 2]]])
        base = np.zeros_like(kind)
        candidate = np.ones_like(kind)
        selected = np.array([[[1, 0, 1, 0, 1]]])
        fraction, oracle, stats = match(kind, cost, mse, base, candidate, selected)
        np.testing.assert_array_equal(fraction, [[[.5, .5, .5, .5, 1]]])
        self.assertEqual(stats, dict(mixed_groups=1, variable_groups=1))
        choices = []
        for pair in combinations(range(4), 2):
            idx = np.array([int(i in pair) for i in range(4)] + [1]).reshape(kind.shape)
            self.assertEqual(r.d.take(cost, idx).sum(), r.d.take(cost, selected).sum())
            choices.append(r.d.take(mse, idx))
        np.testing.assert_array_equal(np.mean(choices, axis=0),
            fraction * mse[..., 1] + (1.-fraction) * mse[..., 0])
        self.assertEqual(min(x.sum() for x in choices), r.d.take(mse, oracle.astype(int)).sum())

    def test_calibration(self):
        y = r.d.labels(np.array([[.2, -.09], [-.02, .01], [.08, .08]]))
        valid = np.array([[True, True], [True, False], [False, False]])
        bins = np.array([[[0, 1], [1, 0]], [[0, 2], [1, 0]], [[3, 3], [3, 3]]])
        sizes, table = r.calibration(y, valid, bins)
        np.testing.assert_allclose(sizes, [[.1, .02], [0., .09]])
        self.assertAlmostEqual(table[0, 1, 2], 9/17)
        p = r.calibrate(np.array([[.25, .10], [.025, .02]]), table, np.array([True, False]))
        np.testing.assert_allclose(p, [[17/35, 18/35], [0., 0.]])

    def test_candidate(self):
        sorted_ids = np.array([[0, 1, 2], [0, 1, 2], [0, 1, 2]])
        self.assertEqual(r.challenge(np.array([0, .1, .2]), 1, sorted_ids), (1, 0.))
        sorted_ids[2, 2] = 4
        self.assertEqual(r.challenge(np.array([0, .1, .2]), 1, sorted_ids), (2, .1))

    def test_smoke(self):
        r.verify_sources()
        z = r.v.stack([r.life(seed, 0) for seed in (151901, 153901, 155901)])
        report = r.aggregate(z)
        self.assertEqual(len(report['panels']), 3)
        ranker, model = r.restore(z, 0)
        words = z['books'][0, 5].tolist()
        seed = int(z['seeds'][0, 5])
        rows, _ = r.v.world(seed, words, True)
        for t, (_, _, x, y, target) in enumerate(rows):
            self.assertRaises(ValueError, r.deploy, words, x, y, ranker, model, .003)
            idx, graph, price = r.deploy(words, x[:48], y[:48], ranker, model, .003)
            self.assertEqual(idx, z['decision'][0, 0, t, 1, 0])
            self.assertEqual(price, z['cost'][0, 0, t, idx])
            self.assertEqual(np.mean((graph.predict(x[64:])-target)**2), z['mse'][0, 0, t, idx])
