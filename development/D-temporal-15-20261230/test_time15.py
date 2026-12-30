"""Synthetic tests of temporal choices, cost accounting and inference."""
import unittest
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import time15 as m


class Cost(unittest.TestCase):
    def test_bill(self):
        z = np.zeros((1,5,4,6))
        d = dict(current=z+1,old=z+2,mac=z+100)
        assert_allclose(m.losses(d),1.2+(.0000000005*(100+10000/6)),atol=1.e-14,rtol=0)

    def test_horizon(self):
        a = np.zeros((2,5,4,6))
        a[...,0] = 4
        a[...,-1] = 8
        values = m.losses(dict(current=a,old=a,mac=0*a))
        assert_allclose(values,2.+m.RESERVE*m.PRICE/6)

    def test_tariff(self):
        a = np.zeros((1,5,4,6))
        p = a.copy()
        p[:,:,2] = 160000
        y = m.losses(dict(current=a,old=a,mac=p))
        assert_allclose(y[:,:,2]-y[:,:,1],.00008)


class Predict(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        gen = np.random.default_rng(108)
        cls.x = gen.random((24,5,14))
        cls.x[:,4] = cls.x[:,1]
        y = gen.random((24,5,4))
        cls.weights = m.fit(cls.x,y,715000)

    def test_types(self):
        z = m.features(self.x).reshape(self.x.shape)
        for i in (0,1,5,9,13):
            assert_array_equal(z[...,i],self.x[...,i])
        for i in (2,3,4,6,7,8,10,11,12):
            assert_allclose(np.exp(z[...,i]),self.x[...,i]+1.e-12)
        self.assertTrue(np.isfinite(m.features(self.x*0)).all())

    def test_shared_stats(self):
        for k in ('mu','sd'):
            a = self.weights[k]
            assert_array_equal(a[2:6],a[6:10])

    def test_last_blind(self):
        z = self.x.copy()
        z[:,:,2:10] = 1.
        orig = m.predict(self.x,self.weights)
        alt = m.predict(z,self.weights)
        assert_array_equal(orig[1],alt[1])
        self.assertGreater(np.max(abs(orig[2]-alt[2])),.0001)

    def test_early_swap(self):
        z = self.x.copy()
        z[:,:,2:6] = self.x[:,:,6:10]
        z[:,:,6:10] = self.x[:,:,2:6]
        orig = m.predict(self.x,self.weights)
        alt = m.predict(z,self.weights)
        assert_array_equal(orig[1:],alt[1:])
        self.assertGreater(np.max(abs(orig[0]-alt[0])),.0001)

    def test_deterministic(self):
        pair = m.predict(self.x,self.weights)
        assert_array_equal(pair[:,:,1],pair[:,:,4])
        assert_array_equal(pair[...,0],0.)

    def test_mask(self):
        y = np.array([[8.,1.,7.,1.],[2.,1.,2.,3.]])
        assert_array_equal(m.choose(y,(1,3)),[1,3])
        assert_array_equal(m.choose(y,(0,1,2,3)),[0,3])

    def test_rule(self):
        x = np.zeros((1,5,14))
        x[...,11] = [.1,.2,.3,.4,.5]
        y = np.zeros((1,5,4))
        y[:,:2,1] = 10
        y[:,2:,3] = 10
        self.assertEqual(m.stump(x,y,(1,3)),(.25,3,1))
        self.assertEqual(m.stump(0*x,y,(1,3)),(-1.,1,1))

    def test_pair_swap(self):
        z = m.predict(self.x,self.weights)
        t = m.policies(self.x,(1,3),z[None],(.4,1,3))
        assert_array_equal(t[:,:,3],t[:,[2,3,0,1,4],0])
        assert_array_equal(np.sort(t[:,:,3],axis=1),np.sort(t[:,:,0],axis=1))

    def test_unseen_future(self):
        z = np.zeros((4,3,24,5,4))
        z[:,:,0,4,3] = 1.
        with self.assertRaises(AssertionError):
            m.policies(self.x,(1,3),z,(.5,1,3))


class Inference(unittest.TestCase):
    def test_constant(self):
        self.assertEqual(m.estimate(np.zeros(48))['p'],1.)
        self.assertEqual(m.estimate(np.ones(48))['p'],0.)
        with self.assertRaises(AssertionError):
            m.estimate(np.ones(240))

    def test_holm(self):
        rows = [dict(p=p,series_won=3,low=1) for p in [.01,.011,.04]]
        self.assertTrue(m.holm(dict(enumerate(rows))))
        assert_allclose([d['holm'] for d in rows],[.03,.03,.04])

    def test_sign(self):
        for n,b in ((1,1),(3,0),(2,-1)):
            self.assertFalse(m.holm({'x':dict(p=0.,series_won=n,low=b)}))

    def test_ambiguity(self):
        z = np.zeros((48,5,4,6))
        y = z.mean(-1)
        y[:,1,3],y[:,4,1] = .4,.8
        a = np.ones((48,5,7),dtype=int)
        a[:,:,6] = 3
        r = m.describe(dict(current=z,old=z,mac=z),y,(1,3),a)
        self.assertFalse(r['passed'])
        self.assertEqual(r['pairs']['1-4']['opposite'],48)
        self.assertEqual(r['pairs']['1-4']['both_right'],0)
        self.assertAlmostEqual(r['pairs']['1-4']['tied_choice_gap'],.2)


if __name__=='__main__':
    unittest.main()
