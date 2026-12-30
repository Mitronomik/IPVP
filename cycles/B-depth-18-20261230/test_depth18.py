"""Synthetic fixtures only. Do not load test or training examples."""
from pathlib import Path
import tempfile
import unittest
import numpy as np
from scipy import stats
import audit18
import depth18 as d


class PairedTests(unittest.TestCase):
    def test_constant_contrasts(self):
        rows = d.family({'tie':np.zeros(12),'up':np.ones(12),'down':-np.ones(12)})
        self.assertEqual(rows['tie']['holm'],1.)
        self.assertEqual(rows['up']['holm'],0.)
        self.assertTrue(rows['up']['passed'])
        self.assertFalse(rows['down']['passed'])
        self.assertFalse(rows['tie']['passed'])

    def test_two_series_insufficient(self):
        y = np.repeat([1.,1.,-.01,-.01],64)
        r = d.family({'two':y})['two']
        self.assertLess(r['holm'],.05)
        self.assertGreater(r['low'],0.)
        self.assertFalse(r['passed'])

    def test_closed_testing(self):
        rng = np.random.default_rng(128)
        rows = {str(i):rng.normal(i/8,1,80) for i in range(5)}
        actual = d.family(rows)
        expected = audit18.family({k:v.tolist() for k,v in rows.items()})
        audit18.check(actual,expected)
        for key,v in rows.items():
            self.assertAlmostEqual(stats.ttest_1samp(v,0).pvalue,actual[key]['p'])

    def test_reject_incomplete(self):
        for v in (np.ones(15),np.full(16,np.nan),np.zeros((16,1))):
            with self.assertRaises(AssertionError):
                d.family({'bad':v})


class Permutations(unittest.TestCase):
    def test_strata(self):
        width = np.array([[3, 3, 6, 6, 6], [3, 3, 6, 6, 9]])
        valid = np.array([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]], dtype=bool)
        grow = np.array([[1, 0, 1, 1, 0], [1, 1, 1, 0, 0]], dtype=bool)
        rates, n = d.matched_rates(width, valid, grow)
        self.assertEqual(n, 2)
        np.testing.assert_allclose(rates, [[.5, .5, 2/3, 2/3, 2/3], [1., 1., 1., 0., 0.]])
        with self.assertRaises(AssertionError):
            d.matched_rates(width, valid, ~grow)

    def test_exhaustive(self):
        from itertools import permutations
        width = np.array([[6, 6, 6, 6, 6]])
        valid = np.ones_like(width, dtype=bool)
        grow = np.array([[1, 0, 0, 1, 0]], dtype=bool)
        rates, _ = d.matched_rates(width, valid, grow)
        utility = np.array([-1., 2., 4., 7., 8.])
        gross = [np.dot(arr, utility) for arr in permutations(grow[0])]
        self.assertAlmostEqual(np.mean(gross), np.dot(rates[0], utility))


class Decisions(unittest.TestCase):
    def test_mask_and_switch(self):
        valid = np.array([[True, True, False]])
        grow = np.array([[True, False, False]])
        rates, _ = d.matched_rates(np.ones_like(valid), valid, grow)
        f = np.full((1, 3, 2), 3.)
        g = np.array([[[1., 4.], [4., 1.], [np.nan, np.nan]]])
        c = d.contrasts(f, g, valid, grow, rates)
        np.testing.assert_array_equal(c['loss_pick'], [[[1., 4.], [3., 3.], [3., 3.]]])
        np.testing.assert_array_equal(c['vs_F'], [[[2., -1.], [0., 0.], [0., 0.]]])
        np.testing.assert_array_equal(c['vs_G'], [[[0., 0.], [1., -2.], [0., 0.]]])
        np.testing.assert_array_equal(c['timing'].sum(axis=1), [[1.5, -1.5]])
        r = d.count_choices(valid, grow, c['growth'][:, :, -1])
        self.assertEqual((r['eligible'], r['taken'], r['missed'], r['false_growth']), (2, 0, 1, 1))

    def test_zero_effect(self):
        valid = np.ones((8, 2), bool)
        grow = np.zeros_like(valid)
        c = d.count_choices(valid, grow, np.zeros_like(valid))
        self.assertEqual((c['tied'], c['useful'], c['held']), (16, 0, 16))


class Horizons(unittest.TestCase):
    def setUp(self):
        self.mask = np.ones((8, 2), bool)
        self.grow = self.mask.copy()
        self.grow[:, 1] = False
        self.f = np.full((8, 2, 4), 1.)
        self.g = self.f.copy()
        self.g[:, 0] = .5
        self.g[:, 1] = 1.5
        self.old = np.full_like(self.mask, 1., dtype=float)

    def report(self, widths, old2=None):
        rates, n = d.matched_rates(widths, self.mask, self.grow)
        c = d.contrasts(self.f, self.g, self.mask, self.grow, rates)
        return d.summarize(c, self.old, self.old if old2 is None else old2, self.mask, self.grow, n)

    def test_correct_flexible(self):
        lines, r = self.report(np.full((8, 2), 3))
        self.assertTrue(r['primary'] and r['practical'])
        self.assertEqual(r['varying_groups'], 8)
        self.assertEqual(r['main']['vs_F']['positive'], 8)
        np.testing.assert_array_equal(lines['timing_late'], .25)

    def test_width_confounded(self):
        _, r = self.report(np.tile([3, 6], (8, 1)))
        self.assertTrue(r['primary'])
        self.assertFalse(r['practical'])
        self.assertEqual(r['varying_groups'], 0)

    def test_fades(self):
        self.g[:, :, 2:] = 1.
        lines, r = self.report(np.full((8, 2), 3))
        self.assertFalse(r['primary'] or r['practical'])
        self.assertTrue(r['main']['vs_G']['passed'])
        self.assertFalse(r['main']['vs_G_late']['passed'])
        self.assertEqual(r['changes'], dict(gained=0, lost=8))
        np.testing.assert_array_equal(lines['vs_G_late'], 0.)

    def test_retention(self):
        old2 = self.old.copy()
        old2[:, 0] = 1.125
        _, r = self.report(np.full((8, 2), 3), old2)
        self.assertTrue(r['primary'])
        self.assertFalse(r['practical'] or r['old']['passed'])


class CrossCheck(unittest.TestCase):
    def test_explicit_peer_average(self):
        rng = np.random.default_rng(42)
        ids = np.array([(s, j) for s in range(4) for j in range(12)])
        width = rng.choice([3, 6, 9], size=(48, 5))
        valid = width < 9
        grow = valid & (rng.random(valid.shape) < .25)
        f, g = rng.random((2, 48, 5, 4))
        old1, old2 = rng.random((2, 48, 5))
        g[~valid] = np.nan
        rate, n = d.matched_rates(width, valid, grow)
        curves = d.contrasts(f, g, valid, grow, rate)
        lines, report = d.summarize(curves, old1, old2, valid, grow, n)
        report['input_sha256'] = 'synthetic'
        ref, rows, matched, summary = audit18.recalculate(ids, width, valid, grow, f, g, old1,
                                                          old2, 'synthetic')
        for k, arr in ref.items():
            np.testing.assert_allclose(curves[k], arr, rtol=0, atol=1e-14)
        for k, arr in lines.items():
            np.testing.assert_allclose(arr, [r[k] for r in rows], rtol=0, atol=1e-14)
        np.testing.assert_array_equal(rate, matched)
        audit18.check(report, summary)


def synthetic(first_seed=181101):
    rng = np.random.default_rng(first_seed)
    seeds = np.array([(s, j) for s in range(first_seed, first_seed+4) for j in range(32)])
    warm = np.where(seeds[:, 1] % 4 >= 2, 160, 12)
    modes = np.array(['blank', 'full'])
    law = rng.integers(2, size=(128, 4))
    scores = rng.normal(size=(128, 2, 4, 3))
    log = np.zeros((128, 2, 4, 10))
    ledger = np.zeros((128, 2, 4, 4, 4))
    panel = np.zeros((128, 4, 2, 2, 4, 4))
    for i in range(128):
        w = 3 if i % 2 == 0 else 6
        for j in range(4):
            scores[i, 1, j, :2] *= int(w < 9 and j != 2)
            prior = int(np.argmax(scores[i, 1, j, :2]))
            paid = (i+j) % 2 if w < 9 else 0
            decision = int(rng.integers(2)) if paid else prior
            route = 2 if paid else decision
            fee = 1360*(w+3)*(w+9) + (3040 if w == 3 else 2560)*w*(w+6)
            log[i, 1, j, :7] = route, decision, w, w+3*decision, prior, fee*paid, 12000
            for b, a in np.ndindex(2, 2):
                if w == 9 and (b or a):
                    continue
                q = w+3*a
                unit = 1200*q*(q+6)
                for k in range(4):
                    charge = 0 if k else (12000 + fee*b)
                    steps = (810000-charge)//unit
                    panel[i, j, b, a, k] = *rng.random(2), charge + unit*steps, steps
            ledger[i, 1, j] = panel[i, j, paid, decision]
            w += 3*decision
    return dict(seeds=seeds, warm=warm, modes=modes, law=law, scores=scores,
                log=log, ledger=ledger, panel=panel)


class Files(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.test = synthetic()
        np.savez(cls.root/'test.npz', **cls.test)
        np.savez(cls.root/'confirm.npz', **synthetic(181201))

    def test_end_to_end(self):
        import json
        from contextlib import redirect_stdout
        import io
        out = self.root/'first'
        with redirect_stdout(io.StringIO()):
            d.run(self.root, out)
        data = json.loads((out/'summary.json').read_text())
        self.assertEqual(set(data), {'passed', 'test', 'confirm'})
        self.assertNotEqual(data['test']['input_sha256'], data['confirm']['input_sha256'])
        with self.assertRaises(FileExistsError):
            d.run(self.root, out)
        with np.load(out/'effects_test.npz', allow_pickle=False) as z:
            self.assertFalse(z['grow'][:, 2].any())
            self.assertTrue((~z['available']).any())
            np.testing.assert_array_equal(z['growth'][~z['available']], 0.)

    def test_bad_rows(self):
        for k,pos in [('panel',(0,1,0,1,2,2)), ('panel',(0,0,1,0,3,3)), ('seeds',(6,0)),
                      ('log',(30,1,0,2)), ('log',(3,1,0,5)), ('log',(7,1,0,4)),
                      ('ledger',(50,1,0,0,0)), ('warm',(42,)), ('law',(1,2))]:
            data = {**self.test, k:self.test[k].copy()}
            data[k][pos] += 2
            with self.subTest(field=k,pos=pos), self.assertRaises(AssertionError):
                np.savez(self.root/'bad.npz', **data)
                d.read(self.root/'bad.npz', 181101)


    def test_audit_and_tampering(self):
        import json
        from contextlib import redirect_stdout
        import io
        out = self.root/'audit'
        with redirect_stdout(io.StringIO()):
            d.run(self.root, out)
            audit18.audit(self.root, out)
            path = out/'summary.json'
            data = json.loads(path.read_text())
            data['confirm']['controls']['timing']['series'][1] += .005
            path.write_text(json.dumps(data))
            with self.assertRaises(AssertionError):
                audit18.audit(self.root, out)

    def test_tampered_archives(self):
        from contextlib import redirect_stdout
        import io
        out = self.root/'tampered'
        with redirect_stdout(io.StringIO()):
            d.run(self.root, out)
            p = out/'effects_test.npz'
            with np.load(p, allow_pickle=False) as z:
                m = dict(z)
            m['rates'][0, 0] += .001
            np.savez(p, **m)
            with self.assertRaises(AssertionError):
                audit18.audit(self.root, out)

    def test_tampered_expense(self):
        data = {**self.test, 'panel':self.test['panel'].copy()}
        data['panel'][1,0,1,1,2,2] += 1
        np.savez(self.root/'expense.npz', **data)
        with self.assertRaises(AssertionError):
            audit18.inspect(self.root/'expense.npz', 181101)


class Description(unittest.TestCase):
    def test_scale_and_rank_ties(self):
        import diagnostic18
        gap = np.array([3., 1., -2., -4.])
        forecast = np.array([2., 1., 1., 0.])
        pick = np.array([True, False, True, False])
        row = diagnostic18.describe(gap, forecast, pick, ~pick, np.ones_like(pick), 8)
        self.assertEqual(row['ranking_auc'], 3.5/4)
        self.assertEqual(row['opportunity'], .5)
        self.assertEqual(row['predicted']['cost'], .25)
        self.assertEqual(row['predicted']['missed'], .125)
        self.assertEqual(row['vs_plateau'], .5)

    def test_undefined_rank(self):
        import diagnostic18
        mask = np.ones(8, bool)
        row = diagnostic18.describe(np.ones(8), np.ones(8), mask, ~mask, mask, 8)
        self.assertIsNone(row['ranking_auc'])
        self.assertEqual(row['predicted']['missed_count'], 0)


if __name__ == '__main__':
    unittest.main()
