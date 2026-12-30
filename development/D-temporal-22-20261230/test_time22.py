"""Synthetic lineage and integrity tests. No held-out trials are required."""
from pathlib import Path
import tempfile
import unittest
import numpy as np
from scipy import stats

import time22 as calc

EQ = np.testing.assert_array_equal


class Inference(unittest.TestCase):
    def setUp(self):
        self.groups = np.repeat([3,5,7,9],32)

    def test_constant_no_effect(self):
        x = calc.paired(np.zeros(128),self.groups)
        self.assertFalse(calc.holm(dict(x=x)))
        self.assertEqual((x['p'],x['low'],x['high']),(1,0,0))

    def test_repeated_tiny_values_do_not_fake_variance(self):
        x = calc.paired(np.full(128,0.000153),self.groups)
        self.assertEqual(x['low'],x['high'])
        self.assertTrue(calc.holm(dict(x=x)))

    def test_line_interval(self):
        v = np.cos(np.arange(128)/5)+.01
        x = calc.paired(v,self.groups)
        g = stats.ttest_1samp(v,0)
        np.testing.assert_allclose([x['p'],x['low'],x['high']],[g.pvalue,*g.confidence_interval()])

    def test_fewer_series_rejected(self):
        with self.assertRaises(AssertionError):
            calc.paired(np.arange(128),self.groups//6)

    def test_nonfinite_rejected(self):
        values = np.ones(128)
        values[-1] = np.inf
        with self.assertRaises(AssertionError):
            calc.paired(values,self.groups)

    def test_mixed_direction_rejected(self):
        x = calc.paired(np.repeat([100.,100.,-1.,-1.],32),self.groups)
        self.assertGreater(x['low'],0.)
        self.assertFalse(calc.holm(dict(x=x)))

    def test_holm_running_max(self):
        rows = {k:dict(p=p,low=.1,series=[1]*4) for k,p in enumerate([.003,.014,.013,.012])}
        self.assertTrue(calc.holm(rows))
        np.testing.assert_allclose([r['holm'] for r in rows.values()],[.012,.036,.036,.036])

    def test_significance_unadjusted_is_not_enough(self):
        rows = {k:dict(p=p,low=.1,series=[1]*4) for k,p in enumerate([.024,.012,.02,.031])}
        self.assertFalse(calc.holm(rows))
        self.assertGreater(rows[0]['holm'],.05)


def fixture():
    """Artificial observations, no Life results."""
    n,t,m = 128,48,len(calc.MODES)
    seeds = np.array([(j,i) for j in range(221101,221105) for i in range(32)])
    bounds = np.tile([11,29],(n,1))
    width = np.full(n,3)
    cause = np.tile(np.repeat([0,2,1],16),(n,1))
    target = np.zeros((n,t),int)
    loss = np.ones((n,t,9))
    loss[...,8] = .8
    q = np.zeros((n,t,m),int)
    q[:,1:] = 1
    proposal = np.full((n,t,5),-1)
    proposal[:,1:,1] = 8
    active = np.where(q==1,8,0)
    bill = np.where(q==1,.8,1.)
    bill[:,1] += .00025
    pred = np.zeros((n,t,3,5))
    pred[:,1:,:,1] = -.1
    valid = np.ones((n,t,5),bool)
    valid[:,0,1] = False
    actual = np.zeros_like(pred)
    actual[:,:,:,2:] = .0006
    actual[:,1,:,1] = -.2+.00025
    return dict(seeds=seeds,bounds=bounds,width=width,cause=cause,target=target,
                loss=loss,proposal=proposal,route=q,action=active,J=bill,pred=pred,
                individual=np.repeat(pred[...,None],3,axis=-1),truth=actual,
                legacy=pred[:,:,0].copy(),valid=valid)


class Readout(unittest.TestCase):
    def setUp(self):
        self.d = fixture()

    def test_analysis(self):
        d = self.d
        calc.validate(d,221101)
        summary,a = calc.analyze(d)
        self.assertEqual(summary['segments'],256)
        self.assertEqual(summary['models']['full']['scores']['all']['events'],128*36)
        self.assertEqual(a['contrast'].shape,(128,4,10))
        self.assertFalse(summary['practical'])
        self.assertFalse(summary['primary'])

    def test_tick_mask(self):
        _,a = calc.analyze(self.d)
        self.assertEqual(a['unchanged_action'].sum(),128*35)
        self.assertEqual(a['high'].sum(),128*(36-18))
        self.assertEqual(a['switched'].sum(),2*128)

    def test_delta(self):
        x = np.arange(60).reshape(4,5,3)/37
        r = calc.forecast(x,x,x[:,:,0])
        self.assertTrue(all((v>0).all() for v in r.values()))
        np.testing.assert_allclose(r['four_one'],1/37**2)
        np.testing.assert_allclose(r['twelve_legacy'],4/37**2)

    def test_last_applied_action(self):
        d = self.d
        d['action'][0,4,0] = 2
        with self.assertRaises(AssertionError):
            calc.validate(d,221101)

    def test_price(self):
        d = self.d
        d['J'][0,1,2] -= .00025
        with self.assertRaises(AssertionError):
            calc.validate(d,221101)

    def test_hidden_postpurchase(self):
        d = self.d
        d['truth'][0,1,0,1] -= .001
        with self.assertRaises(AssertionError):
            calc.validate(d,221101)

    def test_invalid_budget(self):
        d = self.d
        d['valid'][0,1,3] = False
        with self.assertRaises(AssertionError):
            calc.validate(d,221101)

    def test_delayed_read(self):
        d = self.d
        d['valid'][0,0,1] = True
        with self.assertRaises(AssertionError):
            calc.validate(d,221101)

    def test_last_horizon(self):
        d = self.d
        d['truth'][0,-1,1,1] += .01
        with self.assertRaises(AssertionError):
            calc.validate(d,221101)

    def test_ensemble(self):
        d = self.d
        d['individual'][0,3,1,1,2] -= .1
        with self.assertRaises(AssertionError):
            calc.validate(d,221101)

    def test_no_truth(self):
        d = self.d
        d['truth'][0,2,2,2] = np.nan
        with self.assertRaises(AssertionError):
            calc.validate(d,221101)


class Persistence(unittest.TestCase):
    def test_last_runs(self):
        self.assertEqual(list(calc.segments(np.array([2,0,0,0,1,1,2,2,2]))),[(1,4),(6,9)])

    def test_no_run(self):
        self.assertEqual(list(calc.segments(np.ones(7))),[])

    def test_exclude_too_short(self):
        self.assertEqual(list(calc.segments(np.array([1,1,1,1,0,0,1]))),[])

    def flags(self,run,new,bill=.5,target=None):
        d = dict(cause=np.array([[1]+[new]*(len(run)-1)]),
                 action=np.array(run)[None,:,None],J=np.full((1,len(run),1),bill),
                 loss=np.ones((1,len(run),9)),
                 target=np.zeros((1,len(run)),int) if target is None else np.array([target]))
        z = calc.retention(d)
        return dict(zip(calc.FLAGS,z['flags'][0,0]))

    def test_try_and_fall(self):
        f = self.flags([7,8,8,7],2)
        self.assertTrue(f['tried'] and f['fell_back'] and f['returned_old'])
        self.assertFalse(f['last_three'] or f['useful'])

    def test_recover(self):
        f = self.flags([7,8,7,8,8,8],2)
        self.assertTrue(f['tried'] and f['fell_back'] and f['useful'])

    def test_change_without_benefit(self):
        f = self.flags([7,8,8,8],2,1.)
        self.assertTrue(f['last_three'])
        self.assertFalse(f['cheaper'] or f['useful'])

    def test_already_correct(self):
        f = self.flags([8,8,8,8],2)
        self.assertTrue(f['last_three'])
        self.assertFalse(f['wrong_entry'] or f['useful'])

    def test_inside_address_mismatch(self):
        f = self.flags([7,2,1,2],0)
        self.assertTrue(f['last_three'] and f['useful'])
        self.assertFalse(f['exact_three'] or f['exact_useful'])

    def test_moving_address(self):
        f = self.flags([7,2,1,2],0,target=[0,1,0,1])
        self.assertTrue(f['exact_three'] and f['exact_useful'])


if __name__=='__main__':
    unittest.main()

