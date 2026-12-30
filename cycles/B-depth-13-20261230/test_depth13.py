"""Synthetic controls and small out-of-sample tests, without the 53001..53013 histories."""
import itertools
from pathlib import Path
import unittest

import numpy as np
import torch

import depth13 as d


class DataTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(954713)
        self.score = self.rng.normal(size=(5,64))
        self.delta = self.rng.normal(size=(5,64))

    def test_constant_is_missing(self):
        for size in (1,3,7):
            x = np.arange(size,dtype=float)[None]
            y = np.full_like(x,.1)
            for s,t in ((x,y),(y,x)):
                out = d.indicator(s,t,-.2,953177,True)
                np.testing.assert_array_equal(out[...,0],0)
                np.testing.assert_array_equal(out[...,1],1)

    def test_masked_labels_do_not_leak(self):
        target = self.delta.copy()
        for code in (-1e9,1e9,np.nan):
            target[self.score<=0]=code
            np.testing.assert_array_equal(d.indicator(self.score,self.delta,0.,953713,True),
                                          d.indicator(self.score,target,0.,953713,True))
            np.testing.assert_array_equal(d.prev.free(self.score,self.delta,0.),
                                          d.prev.free(self.score,target,0.))

    def test_partial_channel(self):
        ok = self.score>0
        z = d.channels(self.delta,ok,953177,0,True)
        np.testing.assert_array_equal(z[:,0],np.where(ok,self.delta,0.))
        for i in [1,2]:
            np.testing.assert_array_equal(np.sort(z[:,0]),np.sort(z[:,i]))
            np.testing.assert_array_equal(z[:,i][~ok],0.)
        count = (z[:,0]!=z[:,2]).sum(1)
        self.assertTrue((count<=ok.sum(1)//2).all() and (count>0).all())

    def test_prefix_independent_of_partial(self):
        a,b = [d.indicator(self.score,self.delta,.1,953177,k) for k in (True,False)]
        np.testing.assert_array_equal(a[:,:2],b)

    def test_correlation(self):
        result = d.indicator(self.score,self.delta,.1,953177,True)
        for i,(x,y) in enumerate(zip(self.score,self.delta)):
            self.assertAlmostEqual(result[i,0,0],np.corrcoef(x[x>.1],y[x>.1])[0,1])

    def test_scope_and_order(self):
        m = np.arange(64,dtype=float)[None]
        np.testing.assert_array_equal(d.prev.free(m,np.zeros_like(m),.016),[.016])
        np.testing.assert_array_equal(d.engine.refit(m,np.zeros_like(m)),[0.])

    def test_payment_strict(self):
        score = np.array([[.002,.004,.005]])
        self.assertEqual(d.prev.free(score,np.array([[-10.,-.01,1.]]),.002)[0],.004)

    def test_compulsory_expense(self):
        first = dict(score=np.zeros((4,128)),e0=np.full((4,128),.25),
                     error_saved=np.full((4,128),.01),cost=np.full((4,128),.02))
        result = d.costs(first,np.zeros((4,5)),True)[:,:,0]
        np.testing.assert_allclose(result[:,:2,1:],0.)
        np.testing.assert_allclose(result[:,2:,0],128*.24)
        np.testing.assert_allclose(result[:,2:,1],128*.02)
        np.testing.assert_allclose(result[:,2:,2],128*.01*60/288)
        np.testing.assert_allclose(result[:,2:,3],128.)

    def test_independent_substreams(self):
        mask = self.score>0
        draws = [d.channels(self.delta,mask,953177,k,True)[:,1] for k in (0,1,2,3)]
        self.assertEqual(len(set(x.tobytes() for x in draws)),4)

    def test_flat_logits(self):
        main,a = d.prev.choose(np.zeros((2,4,2,2)))
        self.assertFalse(a.any() or main.any())


class DecisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d.engine.d5.prev.setup()
        w,prior,meta = d.models(0)
        data = [d.prepare(953719,j,6,w,prior) for j in range(3)]
        for row in data[:2]:
            row.update(d.outcomes(row,1,w))
        net,state = d.train(953719,*data[:2])
        cls.n,cls.s,cls.b = net,state,w[-1]
        cls.exam = data[2]
        cls.exam.update(d.policy(net,state,cls.exam))
        cls.totals = d.outcomes(cls.exam,3,w)['totals']

    def test_paired_override(self):
        x = self.exam
        for sign in (-1.,1.):
            alt = x['signal'].copy()
            alt[...,0] = sign
            changed = d.features(x,alt)
            np.testing.assert_array_equal(d.features(x)[...,:17],changed[...,:17])
            np.testing.assert_array_equal(changed[:,:,0,:17],changed[:,:,1,:17])

    def test_equal_channel_has_equal_decision(self):
        e = self.exam
        signal = np.repeat(e['signal'][:,:,:1],3,axis=2)
        out = d.policy(self.n,self.s,{**e,'signal':signal})
        np.testing.assert_array_equal(out['buy'][:,:,0],out['buy'][:,:,1])
        np.testing.assert_array_equal(e['buy'][:,:,0],out['buy'][:,:,0])

    def test_coding(self):
        result = self.exam
        np.testing.assert_array_equal(result['natural'][...,1],result['buy'])
        np.testing.assert_array_equal(result['artificial'][:,:,0],result['artificial'][:,:,1])

    def test_true_price_equal(self):
        t = self.totals
        np.testing.assert_array_equal(t[...,2,0,:],t[...,3,0,:])
        np.testing.assert_array_equal(t[...,2,0,:],t[...,4,0,:])

    def test_balance(self):
        panels,channels = d.metrics(self.exam,self.b,self.totals)
        np.testing.assert_allclose(channels['before']+channels['after'],channels['off'],atol=1.e-12)
        np.testing.assert_allclose(channels['off'],channels['gain_kept']-channels['harm'],atol=1.e-12)
        np.testing.assert_allclose(panels['practical']['G'],panels['archive']['G']+panels['probes']['off'])

    def test_partial_not_scored(self):
        panels,_ = d.metrics(self.exam,self.b,self.totals)
        altered = self.totals.copy()
        altered[...,4,:,0] += 100
        other,_ = d.metrics(self.exam,self.b,altered)
        for k,values in panels.items():
            for n,v in values.items():
                np.testing.assert_array_equal(other[k][n],v)

    def test_permutation(self):
        a = np.array([[[0,0],[1,1],[0,1],[1,1]]])
        eligible = np.array([[0,1,1,1]],bool)
        rho = d.permutation(a,eligible)
        exact = np.mean([a[:,[0,*p]] for p in itertools.permutations([1,2,3])],0)
        np.testing.assert_allclose(rho,exact)
        np.testing.assert_allclose(rho.sum(1),a.sum(1))

    def test_absent_permutation(self):
        self.assertFalse(d.permutation(np.zeros((1,2,2)),np.zeros((1,2),bool)).any())

    def test_tied_arms(self):
        totals = np.repeat(self.totals[:,:,:,:1],5,axis=3)
        p,_ = d.metrics(self.exam,self.b,totals)
        for name,keys in d.FAMILIES.items():
            for k in keys:
                np.testing.assert_array_equal(p[name][k],0)

    def test_holm_and_negative(self):
        family = d.prev.holm({'small':dict(low=.01,p=.02),'large':dict(low=1,p=.04),
                              'negative':dict(low=-.1,p=.001)})
        self.assertTrue(family['small']['passed'] and family['large']['passed'])
        self.assertFalse(family['negative']['passed'])
        self.assertAlmostEqual(family['small']['adj'],.04)

    def test_independent_units(self):
        with self.assertRaises(AssertionError):
            d.interval(np.zeros(26))
        self.assertEqual(d.interval(np.zeros(13))['p'],1.)


if __name__=='__main__':
    unittest.main()

