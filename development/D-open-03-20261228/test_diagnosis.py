import unittest
import numpy as np
from experiment import (
    dataset,
    RNN,
    make_quad,
    gradients,
    predict,
    rng,
    features,
    decide,
    trial,
    reload_model,
    OPERATIONS,
)


class Checks(unittest.TestCase):
    def test_paired_worlds(self):
        for transfer in (False, True):
            alert, old, now, future, exam, m, w = make_quad(46, transfer)
            for x in alert:
                np.testing.assert_equal(x, np.repeat(x[:1], 4, 0))
            for d in (now, future, exam):
                for x in d:
                    np.testing.assert_equal(x[:3], np.repeat(x[:1], 3, 0))
            np.testing.assert_allclose(
                m.forward(now[0])[0], w.forward(now[0])[0], atol=1e-14
            )
            self.assertFalse(np.allclose(old[1][0], old[1][2]))

    def test_equivalent(self):
        data, weights = dataset([4, 7], False)
        x, y = data[2]
        for w in weights:
            dg = gradients(w, x, y)
            pred = predict(w, x)[0]
            for i in range(len(x)):
                m = RNN(*(p[i] for p in w))
                d = (x[i, :, None, :], y[i, :, None, :])
                np.testing.assert_allclose(
                    m.forward(d[0])[0][:, 0], pred[i], atol=1e-14
                )
                for g, a in zip(m.grad(d), dg):
                    np.testing.assert_allclose(g, a[i], atol=1e-14)

    def test_mask(self):
        data, (n, w) = dataset([42], False)
        models = [n, n, n, n, w]
        base, _ = features(models, data[:3])
        data[1][1][:] += 100.0
        alt, _ = features(models, data[:3])
        np.testing.assert_equal(base[:, [0, 2]], alt[:, [0, 2]])
        data[2][1][:] += 100.0
        other, _ = features(models, data[:3])
        np.testing.assert_equal(alt[:, :2], other[:, :2])

    def test_gate(self):
        z = rng(5).random((2, 4, 4))
        z[:, 1, 0] = [0.81, 0.79]
        ask, out = decide(z)
        np.testing.assert_equal(ask, [False, True])
        np.testing.assert_equal(out[0], z[0, 1])
        np.testing.assert_equal(out[1], z[1, 3])

    def test_recovery(self):
        record = trial([81])
        x, y = make_quad(81)[4]
        for i in range(4):
            for j, k in enumerate(["start", *OPERATIONS]):
                m = reload_model(record, k, i)
                self.assertAlmostEqual(
                    m.loss((x[i, :, None, :], y[i, :, None, :])),
                    record["exam"][i, j],
                    places=12,
                )
        self.assertAlmostEqual(record["features"][:, 0].std(axis=0).max(), 0.0)
        np.testing.assert_equal(
            record["features"][:3, 2], np.repeat(record["features"][:1, 2], 3, 0)
        )
        self.assertGreater(record["rank_floor"][3], 0.005)
        self.assertTrue(
            np.all(record["exam"][3, :4] >= record["rank_floor"][3] - 1e-10)
        )

    def test_compute(self):
        self.assertEqual(160 * 48 * 3 * 7, 70 * 48 * 3 * 16)


if __name__ == "__main__":
    unittest.main()
