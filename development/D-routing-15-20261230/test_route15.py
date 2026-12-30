"""Synthetic fixtures only. No Life archives required."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import route15 as r
import audit15 as a


def sample(test):
    count,s,t = (16,2026122902,154101) if test else (24,153001,154001)
    ids = np.array([(s+i,k,t+i) for i in range(3 if test else 4) for k in range(count)])
    n = len(ids)
    rng = np.random.default_rng(9510+int(test))
    x = rng.normal(size=(n,5,14))
    x[:,:,0] = rng.choice([3,6,9,12],size=(n,1))
    x[:,4] = x[:,1]
    shape = n,5,4,6
    current = rng.uniform(.01,.1,shape)
    old = rng.uniform(.01,.1,shape)
    mac = np.broadcast_to(np.array([20000,30000,180000,260000])[:,None],shape).copy()
    return dict(seeds=ids,x=x,current=current,old=old,mac=mac)


class Decisions(unittest.TestCase):
    def test_ties(self):
        z = np.zeros((1,4))
        np.testing.assert_array_equal(r.actions(z,z,z,3,0),np.zeros((7,1)))

    def test_eligibility(self):
        z = np.array([[0.,2.,4.,5.],[0.,-.1,-.2,-.3]])
        got = r.actions(z,z,z,1,2)
        np.testing.assert_array_equal(got[:,0],[3,3,1,2,0,2,3])
        np.testing.assert_array_equal(got[:,1],[0,0,0,0,0,2,0])

    def test_class_boundaries(self):
        e = 1.e-10
        x = np.array([[0,e,2*e,2*e],[e,0,e,e],[0,2*e,2*e,2*e],[2*e,0,3*e,3*e]])
        bad,good = r.classes(x)
        np.testing.assert_array_equal(bad,[0,0,1,0])
        np.testing.assert_array_equal(good,[0,0,0,1])

    def test_twins_different_best(self):
        y = np.ones((48,5,4))
        y[:,1,0],y[:,4,1] = 0,0
        z = r.indistinguishable(y)
        self.assertEqual(z['gap'],.5)
        self.assertEqual(z['different_winner'],48)

    def test_identical_twins(self):
        self.assertEqual(r.indistinguishable(np.ones((48,5,4)))['gap'],0)

    def test_constant_columns(self):
        x = np.ones((12,14))
        y = np.ones((12,4))
        y[:,2] = .5
        fit = r.fit(x,y,1)
        self.assertEqual(fit['extra'],2)
        for out in r.predict(fit,x):
            self.assertTrue(np.all(out.argmax(-1)==2))
            self.assertTrue(np.isfinite(out).all())

    def test_gain_versus_frequency(self):
        y = np.ones((12,4))
        y[:-1,1] = .99
        y[-1,1] = 2.
        x = np.ones((12,14))
        g,f,_ = r.predict(r.fit(x,y,1),x)
        self.assertTrue(np.all(g.argmax(-1)==0))
        self.assertTrue(np.all(f.argmax(-1)==1))


class Screening(unittest.TestCase):
    def test_zero_coverage(self):
        margin,c = r.ratios(np.zeros((48,5),bool),np.ones((4,48,5),bool))
        self.assertIsNone(c['fraction'])
        self.assertFalse(c['covered'])
        self.assertTrue(np.all(margin==0))

    def test_coverage_by_line_and_series(self):
        mask = np.zeros((48,5),bool)
        mask[:12] = True
        good = np.ones((4,48,5),bool)
        self.assertFalse(r.ratios(mask,good)[1]['covered'])
        mask[16,:4] = mask[32,:4] = True
        margin,c = r.ratios(mask,good)
        self.assertTrue(c['covered'])
        self.assertEqual(margin[32],.4)
        self.assertEqual(c['fraction'],1)
        self.assertEqual(c['total'],68)

    def test_missing_line(self):
        with self.assertRaises(AssertionError):
            r.estimate(np.ones(47))

    def test_zero_variance(self):
        self.assertEqual(r.estimate(np.ones(48))['p'],0.)
        self.assertEqual(r.estimate(np.zeros(48))['p'],1.)

    def test_monotonic_holm(self):
        rows = {k:dict(p=v,low=1,by_series=[1,1,1]) for k,v in zip('abc',[.018,.02,.023])}
        self.assertFalse(r.family(rows,'abc'))
        for value in rows.values():
            self.assertAlmostEqual(value['holm'],.054)

    def test_positive_single_series(self):
        self.assertFalse(r.family({'a':dict(p=0.,low=1.,by_series=[0,0,1])},'a'))

    def test_budget_limit(self):
        data = sample(True)
        data['mac'][0,:,:,0] = 3390001
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'z.npz'
            np.savez(path,**data)
            with self.assertRaises(AssertionError):
                r.targets(path,48)

    def test_context_tariff_change(self):
        data = sample(True)
        data['mac'][0,4,:,1] += 1
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'z.npz'
            np.savez(path,**data)
            with self.assertRaises(AssertionError):
                r.targets(path,48)

    def test_differing_twins(self):
        data = sample(True)
        data['x'][0,4,5] += .5
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'z.npz'
            np.savez(path,**data)
            with self.assertRaises(AssertionError):
                r.inputs(path,48)

    def test_decisions_without_test_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            np.savez(root/'train.npz',**sample(False))
            d = sample(True)
            np.savez(root/'test.npz',**d)
            p = r.lock(root)
            np.savez(root/'test.npz',x=d['x'],seeds=d['seeds'])
            q = r.lock(root)
            for k in p:
                np.testing.assert_array_equal(p[k],q[k])

    def test_repeated_stream(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            np.savez(root/'train.npz',**sample(False))
            d = sample(True)
            d['seeds'][0,2] = 154001
            np.savez(root/'test.npz',**d)
            with self.assertRaises(AssertionError):
                r.lock(root)

    def test_rebuild_and_reject_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root/'out'
            np.savez(root/'train.npz',**sample(False))
            np.savez(root/'test.npz',**sample(True))
            with redirect_stdout(StringIO()):
                r.run(root,out)
            self.assertTrue(a.audit(root,out))
            s = json.loads((out/'summary.json').read_text())
            s['primary'] = not s['primary']
            (out/'summary.json').write_text(json.dumps(s))
            with self.assertRaises(AssertionError):
                a.audit(root,out)
            with self.assertRaises(FileExistsError):
                r.run(root,out)


if __name__=='__main__':
    unittest.main()
