"""Structural tests on seeds outside the scored sample."""
import unittest
import numpy as np
import torch
import depth4 as b


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        b.prev.setup()
        cls.core,_=b.load_core(41001)
        cls.seed=940841
        cls.net,_=b.fit(cls.core,cls.seed,2048,60)

    def test_blind_before_packet(self):
        x,y,k,q,w=b.draw(self.seed,11,300)
        z=torch.Tensor(x)
        h=b.first(self.core,z)
        p=self.core.read(h).numpy()
        a,g=b.choose(self.net,x,p,k)
        # Keep the complete pre-choice data fixed, alter truth and both packets.
        y[:]=1-y
        q,w=-w,-q
        aa,gg=b.choose(self.net,x,p,k)
        np.testing.assert_array_equal(a,aa)
        np.testing.assert_array_equal(g,gg)
        self.assertTrue(np.all(np.isfinite(b.execute(self.core,z,h,p,k,a,q))))

    def test_only_purchased_observations(self):
        x,y,k,q,w=b.draw(self.seed,11,366)
        z=torch.Tensor(x)
        h=b.first(self.core,z)
        p=self.core.read(h).numpy()
        paid=np.arange(len(x))%3
        first=b.execute(self.core,z,h,p,k,paid,q)
        changed=q.copy()
        changed[(paid!=2)[:,None]|(np.arange(3)>=k[:,None])]*=-1
        self.assertTrue((changed!=q).any())
        second=b.execute(self.core,z,h,p,k,paid,changed)
        np.testing.assert_array_equal(first,second)

    def test_compute_and_acquisition_distinct(self):
        x,y,k,q,w=b.draw(self.seed,11,300)
        z=torch.Tensor(x)
        p=self.core(z).numpy()[:,:2]
        h=b.first(self.core,z)
        pred,net=b.outcomes(self.core,z,h,p[:,0],y,k,q)
        np.testing.assert_allclose(pred[:,:2],p,atol=2e-6)
        np.testing.assert_allclose(.25-(pred.astype(float)-y[:,None])**2-net,
                                   np.tile([.01,.02,.02],(len(x),1)),atol=1.e-12)
        x[:,5]=-x[:,5]
        q1=self.core(torch.Tensor(x)).numpy()[:,:2]
        z1=torch.Tensor(x)
        pred1,_=b.outcomes(self.core,z1,b.first(self.core,z1),q1[:,0],y,k,q)
        self.assertTrue((pred[:,1]!=pred1[:,1]).any())
        np.testing.assert_array_equal(pred[:,2],pred1[:,2])

    def test_threshold_grid(self):
        params,grid=b.calibrate(self.core,self.seed,128)
        x,y,k,q,_=b.draw(self.seed,2,128)
        z=torch.Tensor(x)
        h=b.first(self.core,z)
        p=self.core.read(h).numpy()
        _,u=b.outcomes(self.core,z,h,p,y,k,q)
        brute=np.empty_like(grid)
        for i,j,l in np.ndindex(grid.shape):
            bound=(-1 if i==0 else (i-1)/40)
            who=b.threshold(x,p,k,(bound,j,l))
            brute[i,j,l]=u[np.arange(len(x)),who].mean()
        np.testing.assert_allclose(brute,grid,rtol=0,atol=1e-12)
        picked=b.threshold(x,p,k,params)
        self.assertAlmostEqual(u[np.arange(len(x)),picked].mean(),brute.max(),places=12)

    def test_zero_and_ties(self):
        model=b.network().eval().requires_grad_(False)
        for par in model.parameters():
            par.data.zero_()
        x,y,k,_,_=b.draw(self.seed,11,100)
        p=np.zeros_like(y,float)
        self.assertTrue((b.choose(model,x,p,k)[0]==0).all())
        model[-1].bias.data.fill_(.25)
        self.assertTrue((b.choose(model,x,p,k)[0]==1).all())

    def test_permutation_and_forced_counts(self):
        r,d=b.line(self.seed,True)
        for mode,stage in [('base',21),('new',22)]:
            x=d[mode+'_choices']
            a=x[:,0]
            m=a!=0
            self.assertTrue((x[:,7]==m).all())
            self.assertTrue((x[:,8]==2*m).all())
            random=b.rng(self.seed,stage)
            for _ in range(128):
                changed=a.copy()
                changed[m]=random.permutation(a[m])
                np.testing.assert_array_equal(np.bincount(a),np.bincount(changed))

    def test_replay(self):
        r,a=b.line(self.seed,True)
        q,c=b.line(self.seed,True)
        self.assertEqual(r,q)
        self.assertEqual(set(a),set(c))
        for name,val in a.items():
            np.testing.assert_array_equal(c[name],val,strict=True)


if __name__=='__main__':
    unittest.main()
