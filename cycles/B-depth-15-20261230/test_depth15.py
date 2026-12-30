"""Small artificial cases only. Never opens Life files or evaluates their outcomes."""
import tempfile
from pathlib import Path
import unittest
import numpy as np
import depth15 as d


class Tariff(unittest.TestCase):
    def test_only_new_data(self):
        np.testing.assert_array_equal(d.OFFSET[:, :, [0, 1, 3]], 0)
        np.testing.assert_array_equal(d.OFFSET[1], 0)
        np.testing.assert_allclose(d.OFFSET[:, 0, 2], [-.000072, 0, .0012], rtol=0, atol=1e-14)

    def test_billing(self):
        sample = np.zeros((2, 5, 4, 6))
        data = dict(mac=sample+160000, current=sample+.5, old=sample+.25)
        cost = d.base(data)
        np.testing.assert_allclose(cost[:, :, 0], .45+.00008+.000005)
        np.testing.assert_allclose(cost[:, :, 1], .45+.00008+.000005/6)

    def test_horizon_order(self):
        sample = np.zeros((1, 5, 4, 6))
        after = sample.copy()
        after[..., 1:] += 1
        scored = d.base(dict(current=after, old=sample, mac=sample))
        np.testing.assert_allclose(scored[:, :, 0], 5e-6)
        np.testing.assert_allclose(scored[:, :, 1], (4+5e-6)/6)

    def test_ties_and_prices(self):
        pred = np.zeros((1, 5, 2, 4))
        alt, pick = d.choices(pred)
        np.testing.assert_array_equal(alt, 0)
        np.testing.assert_array_equal(pick[:, :, 0], 2)
        np.testing.assert_array_equal(pick[:, :, 1:], 0)
        pred[..., 1] = -1.e-3
        pred[..., 2] = -2.e-3
        alt, pick = d.choices(pred)
        np.testing.assert_array_equal(alt, 1)
        np.testing.assert_array_equal(pick[:, :, :2], 2)
        np.testing.assert_array_equal(pick[:, :, 2], 1)

    def test_exact_oracle_coverage(self):
        oracle = np.zeros((48, 5, 3, 2))
        act = np.zeros_like(oracle, int)
        oracle[:20, 1, 0, 0] = 2.e-10
        oracle[:20, 1, 2, 0] = -2.e-10
        act[:12, 1, 0, 0] = 2
        report = d.coverage(oracle, act)
        self.assertEqual((20, 12, 12), (report['possible'], report['correct'], report['mixed_lines']))
        self.assertTrue(report['covered'])
        oracle[19, 1, 0, 0] = 1.e-10
        self.assertFalse(d.coverage(oracle, act)['covered'])
        oracle[19, 1, 0, 0] = 2.e-10
        act[11, 1, 0, 0] = 0
        self.assertFalse(d.coverage(oracle, act)['covered'])

    def test_experience_must_beat_every_alternative(self):
        pred = np.zeros((1, 5, 2, 4))
        pred[..., 2] = -.005
        alt, pick = d.choices(pred)
        truth = np.zeros((1, 5, 3, 2, 4))
        truth[..., 0], truth[..., 1], truth[..., 2] = .4, .4, .3
        _, g, oracle = d.comparisons(truth, alt, pick, np.zeros((3, 2), int))
        np.testing.assert_allclose(g['blocked'], .1)
        np.testing.assert_allclose(oracle, -.3)

    def test_permutation_and_rule(self):
        pred = np.ones((1, 5, 2, 4))
        pred[..., 0] = 0
        pred[:, :2, :, 2] = -.008
        truth = np.zeros((1, 5, 3, 2, 4))
        truth[:, :2, :, :, 2] = 1.
        alt, pick = d.choices(pred)
        losses, _, _ = d.comparisons(truth, alt, pick, np.zeros((3, 2), int))
        np.testing.assert_allclose(losses['permuted'][0, :2], .4)
        np.testing.assert_allclose(losses['permuted'][0, 2:], 0)
        np.testing.assert_allclose(losses['rule14'][0, :2, 0, 0], 1.)
        np.testing.assert_allclose(losses['rule14'][0, :2, 0, 1], 0.)
        np.testing.assert_allclose(losses['rule14'][0, :2, 1:], 0.)

    def test_locked_policy_charged_at_actual_price(self):
        pred = np.zeros((1, 5, 2, 4))
        pred[..., 2] = -.0009
        truth = pred[:, :, None]+d.OFFSET
        alt, pick = d.choices(pred)
        losses, _, _ = d.comparisons(truth, alt, pick, np.zeros((3, 2), int))
        np.testing.assert_allclose(losses['nominal'][:, :, 2], .0003)
        np.testing.assert_allclose(losses['net'][:, :, 2], 0.)


class Regression(unittest.TestCase):
    def test_constant_dataset(self):
        x = np.zeros((4, 5, 14))
        y = np.broadcast_to(np.array([1., 0, 2., 4.]), (4, 5, 2, 4))
        model = d.fit(x, y)
        pred = d.forecast(model, x)
        np.testing.assert_allclose(pred, y-1)
        np.testing.assert_array_equal(model['simple'], 1)

    def test_predictions_have_no_context_identifier(self):
        rng = np.random.default_rng(108)
        x = rng.normal(size=(4, 5, 14))
        y = rng.normal(size=(4, 5, 2, 4))
        x[:, 4] = x[:, 1]
        model = d.fit(x, y)
        y[:] = np.nan
        pred = d.forecast(model, x)
        self.assertTrue(np.all(np.isfinite(pred)))
        np.testing.assert_array_equal(pred[:, 4], pred[:, 1])
        np.testing.assert_array_equal(d.forecast(model, x[::-1]), pred[::-1])

    def test_all_lines_required(self):
        with self.assertRaises(AssertionError):
            d.interval(np.zeros(240))
        self.assertEqual(d.interval(np.ones(48))['p'], 0.)
        self.assertEqual(d.interval(np.zeros(48))['p'], 1.)

    def test_p_adjustment(self):
        family = d.holm(dict(x=dict(low=1., p=.016), y=dict(low=-1., p=.017),
                             z=dict(low=1., p=.049)))
        self.assertTrue(family['x']['passed'])
        self.assertAlmostEqual(family['y']['holm'], .048)
        self.assertFalse(family['y']['passed'])
        self.assertTrue(family['z']['passed'])

    def test_inputs(self):
        n = 4
        x = np.zeros((n, 5, 14))
        a = np.zeros((n, 5, 4, 6))
        s = np.stack((np.zeros(n), np.arange(n), np.ones(n)), 1).astype(int)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'case.npz'
            def read():
                np.savez(path, x=x, seeds=s, current=a, old=a, mac=a+160000)
                d.read(path, n)
            read()
            s[0, 1] = 2
            with self.assertRaises(AssertionError):
                read()
            s[0, 1] = 0
            x[1, 1, 0] = 1
            with self.assertRaises(AssertionError):
                read()
            x[1, 4, 0] = 1
            a[0, 0, 0, 0] = np.nan
            with self.assertRaises(AssertionError):
                read()


if __name__ == '__main__':
    unittest.main()
