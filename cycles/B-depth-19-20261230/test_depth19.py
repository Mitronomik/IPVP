"""Synthetic fixtures only. Do not load test or training examples."""
from pathlib import Path
import tempfile
import unittest
import numpy as np
from scipy import stats
import audit19
import graph19
import depth19 as d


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
        expected = audit19.family({k:v.tolist() for k,v in rows.items()})
        audit19.check(actual,expected)
        for key,v in rows.items():
            self.assertAlmostEqual(stats.ttest_1samp(v,0).pvalue,actual[key]['p'])

    def test_reject_incomplete(self):
        for v in (np.ones(15),np.full(16,np.nan),np.zeros((16,1))):
            with self.assertRaises(AssertionError):
                d.family({'bad':v})


class Resampling(unittest.TestCase):
    def test_strata(self):
        w = d.bootstrap_weights(128, 19)
        self.assertEqual(w.shape, (2000,128))
        np.testing.assert_array_equal(w.reshape(2000,4,32).sum(2), 32)
        np.testing.assert_array_equal(w, d.bootstrap_weights(128, 19))

    def test_cluster(self):
        w = d.bootstrap_weights(16, 19)
        base = np.ones((16,4), bool)
        ok = base.copy()
        ok[:, 1:] = False
        for key in ('value','low','high'):
            self.assertEqual(d.fraction(ok,base,w)[key], .25)
        zero = ~base
        self.assertIsNone(d.fraction(zero, zero, w)['value'])
        rare = base.copy()
        rare[1:] = False
        self.assertIsNone(d.fraction(rare,rare,w)['low'])
        with self.assertRaises(AssertionError):
            d.fraction(ok,zero,w)

    def test_percentiles(self):
        random = np.random.default_rng(99)
        valid = random.random((32,4)) < .5
        ok = valid & (random.random((32,4)) < .7)
        a = d.fraction(ok,valid,d.bootstrap_weights(32,77))
        b = audit19.ratio(ok,valid,audit19.draws(32,77))
        audit19.check(a,b)


def synthetic(first_seed=191101):
    rng = np.random.default_rng(first_seed)
    seeds = np.array([(s, j) for s in range(first_seed, first_seed+4) for j in range(32)])
    warm = np.where(seeds[:, 1] % 4 >= 2, 160, 12)
    modes = np.array(['blank', 'full'])
    law = rng.integers(2, size=(128, 4))
    variants = np.array(['history','scalar','full','nodes'])
    predictions = rng.normal(size=(128, 4, 4, 3, 2))
    predictions[:, 2, 2, :, :] = 0.
    scores = np.zeros((128,4,4,3))
    scores[..., 1:] = predictions.mean(axis=3) - .5*predictions.std(axis=3)
    log = np.zeros((128, 2, 4, 10))
    ledger = np.zeros((128, 2, 4, 4, 4))
    panel = np.zeros((128, 4, 2, 2, 4, 4))
    for i in range(128):
        w = 3 if i % 2 == 0 else 6
        for j in range(4):
            prior = int(w < 9 and scores[i,j,2,1] > 0)
            route = int(scores[i,j,2].argmax()) if w < 9 else 0
            paid = int(route == 2)
            decision = int(rng.integers(2)) if paid else prior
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
                log=log, ledger=ledger, panel=panel, predictions=predictions, variants=variants)


class Files(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.test = synthetic()
        np.savez(cls.root/'test.npz', **cls.test)
        np.savez(cls.root/'confirm.npz', **synthetic(191201))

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
            self.assertFalse(z['choice'][:, 2, 0].any())
            self.assertTrue((~z['available']).any())
            np.testing.assert_array_equal(z['gap'][~z['available']], 0.)

    def test_bad_rows(self):
        for k,pos in [('panel',(0,1,0,1,2,2)), ('panel',(0,0,1,0,3,3)), ('seeds',(6,0)),
                      ('log',(30,1,0,2)), ('log',(3,1,0,5)), ('log',(7,1,0,4)),
                      ('ledger',(50,1,0,0,0)), ('warm',(42,)), ('law',(1,2)), ('scores',(0,0,3,1)), ('predictions',(0,0,1,1,0))]:
            data = {**self.test, k:self.test[k].copy()}
            data[k][pos] += 2
            with self.subTest(field=k,pos=pos), self.assertRaises(AssertionError):
                np.savez(self.root/'bad.npz', **data)
                d.read(self.root/'bad.npz', 191101)


    def test_audit_and_tampering(self):
        import json
        from contextlib import redirect_stdout
        import io
        out = self.root/'audit'
        with redirect_stdout(io.StringIO()):
            d.run(self.root, out)
            audit19.audit(self.root, out)
            path = out/'summary.json'
            data = json.loads(path.read_text())
            data['confirm']['controls']['vs_F']['series'][1] += .005
            path.write_text(json.dumps(data))
            with self.assertRaises(AssertionError):
                audit19.audit(self.root, out)

    def test_tampered_archives(self):
        from contextlib import redirect_stdout
        import io
        out = self.root/'tampered'
        with redirect_stdout(io.StringIO()):
            d.run(self.root, out)
            p = out/'effects_test.npz'
            with np.load(p, allow_pickle=False) as z:
                m = dict(z)
            m['gap'][0, 0] += .001
            np.savez(p, **m)
            with self.assertRaises(AssertionError):
                audit19.audit(self.root, out)

    def test_tampered_expense(self):
        data = {**self.test, 'panel':self.test['panel'].copy()}
        data['panel'][1,0,1,1,2,2] += 1
        np.savez(self.root/'expense.npz', **data)
        with self.assertRaises(AssertionError):
            audit19.inspect(self.root/'expense.npz', 191101)


class Verdict(unittest.TestCase):
    def setUp(self):
        self.panel = np.zeros((16,4,2,4,4))
        self.panel[..., 1] = 1.25
        self.panel[:, :, 0, :, 0] = 1.25
        self.panel[:, :, 1, :, 0] = np.array([0.,2.5,0.,2.5])[:,None]
        pred = np.zeros((16,4,3,3))
        pred[:,:,0,:] = np.array([1.,-1.,1.,-1.])[:,None]
        pred[:,:,1:] = -pred[:,:,0:1]
        width = np.tile([3,3,6,6], (16,1))
        self.meta = dict(ids=np.arange(32).reshape(16,2), available=width<9,
                         predictions=pred, width=width)

    def evaluate(self):
        curves, lines, old = d.effects(self.meta, self.panel)
        return curves, lines, d.summarize(self.meta,curves,lines,old)

    def test_strict_winner(self):
        curves, lines, report = self.evaluate()
        self.assertTrue(report['primary'] and report['practical'])
        np.testing.assert_array_equal(lines['mse_scalar'], 4.)
        np.testing.assert_array_equal(lines['gain_nodes'], 1.)
        np.testing.assert_array_equal(lines['vs_G'], .5)
        np.testing.assert_array_equal(curves['sqerr'][...,0], 0.)
        self.assertEqual(report['by_width']['full']['width3']['precision']['value'], 1.)

    def test_unavailable_choice(self):
        self.meta['available'][:,2:] = False
        self.meta['width'][:,2:] = 9
        self.panel[:,2:,1] = 0.
        curves, lines, report = self.evaluate()
        np.testing.assert_array_equal(lines['gain_nodes'], .5)
        np.testing.assert_array_equal(curves['sqerr'][:,2:], 0.)
        np.testing.assert_array_equal(lines['mse_nodes'], 2.)
        np.testing.assert_array_equal(curves['choice'][:,2:], False)
        self.assertEqual(report['by_width']['full']['all']['eligible'], 32)
        self.assertIsNone(report['by_width']['full']['width6']['mse'])

    def test_spread_changes_choice_only(self):
        self.meta['predictions'][:,0,0] = [-2.,1.,4.]
        self.meta['predictions'][:,2,0] = 0.
        curves, _, report = self.evaluate()
        np.testing.assert_array_equal(curves['choice'][...,0], False)
        np.testing.assert_array_equal(curves['sqerr'][:,0,0], 0.)
        self.assertFalse(report['coverage'] or report['practical'])
        self.assertTrue(report['primary'])

    def test_cluster_coverage(self):
        self.meta['predictions'][11:,:,0] = -1.
        _, _, report = self.evaluate()
        self.assertFalse(report['coverage'])
        self.meta['predictions'][11,0,0] = 1.
        _, _, report = self.evaluate()
        self.assertTrue(report['coverage'])

    def test_guard_late_retention(self):
        self.panel[:,:,1,:2,1] = 1.5
        self.assertTrue(self.evaluate()[2]['old']['passed'])
        self.panel[:,:,1,2:,1] = 1.5
        self.assertFalse(self.evaluate()[2]['old']['passed'])

    def test_forecast_alone_insufficient(self):
        self.meta['predictions'][:,:,1:] = self.meta['predictions'][:,:,0:1] * 2
        _, lines, report = self.evaluate()
        np.testing.assert_array_equal(lines['mse_nodes'],1.)
        np.testing.assert_array_equal(lines['gain_nodes'],0.)
        self.assertFalse(report['primary'] or report['practical'])


class Geometry(unittest.TestCase):
    def setUp(self):
        r = np.random.default_rng(42)
        self.node = np.zeros((9,13))
        self.node[:6,:12] = r.normal(size=(6,12))
        self.node[:6,12] = 1.
        self.edge = np.zeros((9,9))
        self.edge[:6,:6] = r.normal(size=(6,6))
        self.ctx = r.normal(size=27)
        shape = {'a':(12,8), 'b':8, 'self':(8,8), 'into':(8,8), 'out':(8,8), 'bias':8,
                 'p':(35,24), 'q':24, 'r':(24,2), 's':2, 'offset':(4,2)}
        self.model = {k:r.normal(scale=.25,size=n) for k,n in shape.items()}

    def test_fixed_reference(self):
        x,b,w = self.node,self.edge,self.model
        mask = x[:,12:13]
        v = np.tanh(x[:,:12] @ w['a'] + w['b'])*mask
        h = np.tanh(v @ w['self'] + (b @ v) @ w['into'] + (b.T @ v) @ w['out'] + w['bias'])
        context = np.r_[self.ctx,(h*mask).sum(axis=0)/mask.sum()]
        result = (np.tanh(context @ w['p']+w['q']) @ w['r']+w['s'])/100-w['offset'][2]
        np.testing.assert_allclose(graph19.evaluate(x,b,self.ctx,w,'full'),result,atol=1e-14,rtol=0)

    def test_permutation(self):
        other, reordered = graph19.reorder(self.node,self.edge)
        for mode in ('full','nodes','scalar'):
            expected = graph19.evaluate(self.node,self.edge,self.ctx,self.model,mode)
            a = graph19.evaluate(other,reordered,self.ctx,self.model,mode)
            b = graph19.evaluate(self.node,reordered,self.ctx,self.model,mode)
            np.testing.assert_allclose(a,expected,atol=1e-14,rtol=0)
            if mode == 'full':
                self.assertGreater(np.abs(b-expected).max(),1.e-6)
            else:
                np.testing.assert_array_equal(b,expected)
        self.edge[7,0] = 1.
        with self.assertRaises(AssertionError):
            graph19.reorder(self.node,self.edge)

    def test_real_weight_correspondence(self):
        a,b = self.node[:6],self.edge[:6,:6]
        packed = np.r_[a[:,:4].ravel(),b.ravel(),a[:,4:6].T.ravel(),a[:,6],np.zeros(152)]
        self.assertEqual(graph19.geometry(self.node,self.edge,packed),6)
        with self.assertRaises(AssertionError):
            graph19.geometry(self.node,self.edge.T,packed)

    def test_changed_advice(self):
        pred = np.zeros((2,3,3,2))
        pred[0] = .2
        updated = pred.copy()
        updated[0] = -.1
        width = np.tile([3,6,9],(2,1))
        gap = np.ones_like(width, float)
        result = graph19.diagnostics(pred,pred,updated,gap,width)
        self.assertEqual(result['eligible']['direct_switch'],2)
        self.assertEqual(result['eligible']['route_switch'],2)
        self.assertEqual(result['eligible']['gain_original'],.5)


if __name__ == '__main__':
    unittest.main()
