"""Structural and negative controls. Smoke data use no scored seed."""
import unittest
import numpy as np
import depth3 as d


class TestDelay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d.prev.setup()
        cls.seed=940841
        cls.data=d.line(cls.seed,small=True)

    def test_arrival_and_expiry(self):
        p=np.full((1,40),.9)
        y=np.zeros((1,40),dtype='int8')
        rare=np.zeros_like(y,bool)
        rare[0,2]=True
        # The packet for origin 2 appears at 9. On that decision it is 7 steps old.
        v=d.history(p,y,rare,3)[0]
        np.testing.assert_array_equal(v[:9],0.)
        np.testing.assert_allclose(v[9],[1/8,-.56,7/32,1/24,-.56,7/32])
        np.testing.assert_allclose(v[16],[1/8,-.56,14/32,1/24,-.56,14/32])
        np.testing.assert_allclose(v[17],[0,0,0,1/24,-.56,15/32])
        np.testing.assert_array_equal(v[33:],0.)

    def test_future_and_missing_outcomes(self):
        z=self.data
        y=z['y'][0]
        p=z['p'][...,0]
        for j,delay in enumerate(d.DELAYS):
            h=d.history(p,y,z['rare'],j)
            future=y.copy()
            future[:,48:]=1-future[:,48:]
            n=49+delay
            np.testing.assert_array_equal(h[:,:n],d.history(p,future,z['rare'],j)[:,:n])
            invisible=y.copy()
            invisible[~d.mask(z['rare'],j)]^=1
            np.testing.assert_array_equal(h,d.history(p,invisible,z['rare'],j))

    def test_order_and_age(self):
        z=self.data
        y=z['y'][0]
        for j in (0,1):
            base=d.history(z['p'][...,0],y,z['rare'],j)[:,:-6]
            late=d.history(z['p'][...,0],y,z['rare'],j+2)[:,6:]
            for off in (0,3):
                np.testing.assert_array_equal(base[...,off:off+2],late[...,off:off+2])
                np.testing.assert_allclose(late[...,off+2]-base[...,off+2],
                    (base[...,off]>0)*6/32,atol=1e-7)

    def test_trajectories(self):
        z=self.data
        x,rare,y,cuts=d.draw(self.seed,11,4)
        self.assertTrue(((cuts[:,0]>=32)&(cuts[:,0]<=40)).all())
        self.assertTrue(((cuts[:,1]-cuts[:,0]>=40)&(cuts[:,1]-cuts[:,0]<=48)).all())
        for i,(a,b) in enumerate(cuts):
            np.testing.assert_array_equal(y[0,i,:a],y[1,i,:a])
            np.testing.assert_array_equal(y[0,i,b:],y[1,i,b:])
            np.testing.assert_array_equal(y[0,i,:b],y[2,i,:b])
            for j,dly in enumerate(d.DELAYS):
                q=z['choices'][j,:,i]
                for w,t in ((1,a),(2,b)):
                    np.testing.assert_array_equal(q[0,:t+1+dly],q[w,:t+1+dly])

    def test_empty(self):
        z=self.data
        q=z['choices'][4]
        np.testing.assert_array_equal(q[0],q[1])
        np.testing.assert_array_equal(q[0],q[2])
        row=d.metric(z,4)
        for tag in ('loss','restore'):
            self.assertEqual(row[tag+'_17_pair'],0)
            self.assertEqual(row[tag+'_unseen24'],1)
        self.assertEqual(row['passed'],0)

    def test_fixed_grid_sanity(self):
        z=self.data
        core,_=d.load_core(41001)
        x,m,y=d.draw(self.seed,2,3)
        p=d.forecasts(core,x)
        v=d.value(p,y)
        self.assertEqual(z['fixed'],v.mean((0,1)).argmax())
        for ch in range(5):
            h=d.history(p[...,0],y,m,ch)
            def score(params):
                a=d.threshold(h,p[...,0],params)
                return np.take_along_axis(v,a[...,None],-1).mean()
            best=score(z['rule'][ch])
            sample=((k,cut,lo/20,hi/20) for k in (1,4) for cut in (-1,-.05,0,.1)
                    for hi in range(11) for lo in range(hi+1))
            self.assertTrue(all(score(c)<=best+1e-12 for c in sample))

    def test_small_retrain(self):
        z=d.line(self.seed,small=True)
        for k in z:
            np.testing.assert_array_equal(self.data[k],z[k],strict=True)


if __name__=='__main__':
    unittest.main()
