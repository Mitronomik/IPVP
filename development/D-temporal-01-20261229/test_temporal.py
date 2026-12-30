"""Structural checks on separate small seeds. No access to scored sets."""
import unittest
import temporal as m
import numpy as np


class Structure(unittest.TestCase):
    def setUp(self):
        m.setup()
        m.torch.manual_seed(557)
        self.models={k:m.network(k) for k in m.NETWORKS}
        self.n=48
        self.a=m.common_schedule(77691,self.n,False)
        self.q,self.b,self.u=m.events(77691,self.n,False)

    def test_paired_worlds(self):
        for v in (self.q,self.b):
            self.assertTrue(np.all(v[:,:,:5]==v[:1,:,:5]))
        self.assertFalse(self.q[2,:,5:].any())
        self.assertFalse((self.q[0,:,5:] & self.q[1,:,5:]).any())
        for i,k in ((4,3),(5,5)):
            for a in self.q[i,:,5:]:
                self.assertTrue((np.diff(np.flatnonzero(a))==k).all())

    def test_history(self):
        y=m.at(self.b[1],self.a)
        z=m.history(self.a,y)
        self.assertTrue((z[:,0]==0).all())
        for t in range(m.T):
            p=self.a.copy()
            p[:,t:]=(p[:,t:]+1)%4
            b=y.copy()
            b[:,t:]=~b[:,t:]
            np.testing.assert_array_equal(m.history(p,b)[:,t],z[:,t])
        dt=4+np.diff(self.a,axis=1)
        np.testing.assert_allclose(z[:,2:,-1,-1]*7,dt[:,:-1],rtol=1.e-6)
        np.testing.assert_array_equal(z[:,1:,-1,4],y[:,:-1])

    def test_closed_loop(self):
        data=m.evaluate(77691,self.models,self.n)
        for j,k in enumerate(m.POLICIES):
            tr=data['trace'][j]
            phases=tr%4
            dt=4+np.diff(phases.astype(int),axis=-1)
            self.assertEqual(phases.shape,(6,self.n,12))
            self.assertTrue(np.min(dt)>=1 and np.max(dt)<=7)
            for i,world in enumerate(self.b):
                origin=self.a if k.startswith('sham_') else phases[i]
                np.testing.assert_array_equal(tr[i]//4,m.at(world,origin))
            before=phases[1]
            new=self.b[1].copy()
            new[:,6:]=~new[:,6:]
            after,_=m.choose(k,self.models,new,self.a)
            np.testing.assert_array_equal(before[:,:7],after[:,:7])
            if not k.startswith('sham_'):
                # Changing the complete unobserved table must have no effect.
                altered=self.b[1] ^ (before[:,:,None]!=np.arange(4))
                p,y=m.choose(k,self.models,altered,self.a)
                np.testing.assert_array_equal(before,p)
                np.testing.assert_array_equal(tr[1]//4,y)
        self.assertTrue(np.isnan(data['brier'][0,2]).all())
        self.assertTrue(np.isfinite(data['brier'][:,0]).all())

    def test_contiguous_train_prefix(self):
        x,a,y,ix=m.training_data(77692,128,12)
        _,b,_=m.events(77692,128,True)
        np.testing.assert_array_equal(y,m.at(b,a))
        self.assertTrue((ix>=0).all() and (ix<128*12).all())
        self.assertTrue((x[:,0]==0).all())


if __name__=='__main__':
    unittest.main()
