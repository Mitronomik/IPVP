"""Paired price and information controls using non-exam streams."""
import unittest
import numpy as np
import depth14 as m


class QuoteTests(unittest.TestCase):
    def sequence(self,choices):
        return m.sequence(np.array(choices,bool)[:,None],np.array([-.02,-.01,.04,.03])[:,None])

    def test_purchase_terminal(self):
        first,second,net=self.sequence([1,0,1,1])
        self.assertTrue(first.all())
        self.assertFalse(second.any())
        np.testing.assert_array_equal(net,-.02)

    def test_renew(self):
        _,second,net=self.sequence([0,0,1,0])
        np.testing.assert_array_equal(second[:,0],[False,False,True,False])
        np.testing.assert_array_equal(net[:,0],[0.,0.,.04,0.])

    def test_decline(self):
        _,second,net=self.sequence([0,0,0,0])
        self.assertFalse(second.any())
        self.assertFalse(net.any())

    def test_unprofitable_resumption(self):
        _,_,net=self.sequence([0,1,0,0])
        self.assertEqual(net[1,0],-.01)

    def test_conditional_permutation(self):
        b=np.zeros((1,2,2,1,3,1),bool)
        b[0,0,0,0,0,0]=True
        b[0,1,1,0,2,0]=True
        first,second,_=m.sequence(b,np.ones_like(b,float))
        rho,n=m.shuffle(first,second)
        self.assertEqual(n,1)
        np.testing.assert_array_equal(rho[0,0,0],0.)
        np.testing.assert_allclose(rho[0,1,1,:,2],1/3)
        self.assertAlmostEqual(float((rho-second).sum()),0.)

    def test_permutation_after_unanimous_purchase(self):
        first=np.ones((1,2,2,1,1,2),bool)
        second=np.zeros((1,2,2,1,4,2),bool)
        rho,n=m.shuffle(first,second)
        self.assertEqual(n,0)
        self.assertFalse(rho.any())

    def test_no_second_purchase(self):
        with self.assertRaises(AssertionError):
            m.shuffle(np.ones((1,2,2,1,1,2),bool),np.ones((1,2,2,1,4,2),bool))

    def test_holm_does_not_reward_negative(self):
        q=m.old.prev.holm(dict(x=m.old.interval([-1.]*13)))
        self.assertFalse(q['x']['passed'])


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        m.engine.d5.prev.setup()
        s=954883
        w,prior,_=m.old.models(0)
        t,c,e=[m.old.prepare(s,j,7,w,prior) for j in range(3)]
        for row in (t,c):
            row.update(m.old.outcomes(row,1,w))
        n,v=m.fit(s,t,c)
        e.update(m.policy(n,v,e))
        cls.train,cls.cal,cls.e=t,c,e
        cls.n,cls.v=n,v
        cls.t=m.old.outcomes(e,3,w)['totals']

    def test_unseen_price_not_training(self):
        self.assertAlmostEqual(self.v['x_mean'][-1],sum([1.,.5,.1])/3)
        self.assertFalse(np.any(m.inputs(self.train,m.PRICES[:3])[...,-1]==.3))

    def test_absence_appears_in_training(self):
        self.assertAlmostEqual(self.v['x_mean'][-2],.5)
        self.assertAlmostEqual(self.v['x_std'][-2],.5)

    def test_no_difference_missing(self):
        values=self.e['predicted']
        for k in (1,2):
            np.testing.assert_array_equal(values[:,:,0,1],values[:,:,k,1])

    def test_no_hidden_future(self):
        damaged={**self.e,'totals':np.full(self.t.shape,np.nan)}
        np.testing.assert_array_equal(m.policy(self.n,self.v,damaged)['buy'],self.e['buy'])

    def test_no_hidden_scores(self):
        z={**self.e,'signal':self.e['signal'].copy()}
        z['signal'][...,0]=1.
        np.testing.assert_array_equal(m.inputs(self.e,m.PRICES)[:,:,:,1],m.inputs(z,m.PRICES)[:,:,:,1])

    def test_no_code_dependence(self):
        np.testing.assert_array_equal(m.inputs(self.e,m.PRICES,-1.),m.inputs(self.e,m.PRICES,1.))

    def test_discount_only_resource(self):
        gain,c=m.returns(self.t,self.e['a'],m.PRICES)
        for k in (0,2):
            np.testing.assert_array_equal(c[...,0,:,k],c[...,2,:,k])
        spend=self.t.mean(2)[:,:,2:,0,1]
        np.testing.assert_allclose(gain[:,:,:,0,2]-gain[:,:,:,0,0],
                                   .9*spend[...,None]/[256,4224],atol=1.e-12)

    def test_unchanged_physical_cost(self):
        new=self.t.copy()
        new[0,0,0,3,0,1]+=.1
        with self.assertRaises(AssertionError):
            m.returns(new,self.e['a'],m.PRICES)

    def test_holdout_excluded(self):
        e={**self.e,'buy':self.e['buy'].copy()}
        e['buy'][...,3,:]^=True
        e['buy'][:,:,2]^=True
        self.assertEqual(m.measure(1,e,self.t)[0],m.measure(1,self.e,self.t)[0])

    def test_coverage_guard(self):
        row,extra=m.measure(1,self.e,self.t)
        self.assertEqual(len(extra),96)
        self.assertGreaterEqual(row['eligible'],row['correct'])

    def test_calibration_only(self):
        y=m.returns(self.cal['totals'],self.cal['a'],m.PRICES)[0]
        np.testing.assert_array_equal(y.mean((0,1,2,3))>0,self.e['simple'])

    def test_prior_is_valid(self):
        self.assertTrue(np.all((self.e['old']==2)|(self.e['old']==self.e['a'])))
        self.assertTrue(np.isfinite(self.e['predicted']).all())


if __name__=='__main__':
    unittest.main()
