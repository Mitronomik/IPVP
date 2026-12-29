"""Checks on isolated seeds. No use of registered test cases."""
import unittest
import torch
import numpy as np
import depth as d


class DepthTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d.setup()
        torch.manual_seed(777770)
        cls.core = d.Core().eval().requires_grad_(False)
        cls.x = d.draw(d.rng(777771,1),'base',120)[0]

    def test_graph(self):
        # A reading at node 4 cannot affect the first node up to and including pass 2.
        x = torch.Tensor([[1,1,1,1,1,1,1,1,1,1,1],
                         [1,1,1,1,1,1,1,-1,1,1,1]])
        p = self.core(x).numpy()
        np.testing.assert_array_equal(p[0,:2],p[1,:2])
        self.assertNotEqual(p[0,2],p[1,2])
        # Simultaneous reversal of signs preserves uncertainty.
        rev = x.clone()
        rev[:,4:8] *= -1
        np.testing.assert_allclose(self.core(rev).numpy(),1-p,rtol=0,atol=2e-6)

    def test_observation(self):
        for i,mode in enumerate(d.MODES):
            x,y = d.draw(d.rng(777772,i),mode,128)
            self.assertTrue(np.all(np.abs(x[:,4:8])<=x[:,:4]))
            self.assertTrue(np.all((x[:,4:8]+x[:,:4])%2==0))
            self.assertTrue(np.all(abs(x[:,8:])==1))
            self.assertTrue(np.all((y==0)|(y==1)))
        x = np.array([[1,1,1,1,1,-1,1,1,-1,-1,1]])
        self.assertAlmostEqual(d.known(x)[0],256/257)

    def test_stop_spends_no_extra(self):
        # Forced controls, accounting for the actual number of applications.
        z=torch.Tensor(self.x)
        saved=z.clone()
        gate=d.Gate().eval().requires_grad_(False)
        for v in gate.parameters():
            v.zero_()
        for i,b in enumerate(((0.,0.),(.1,0.),(0.,.1))):
            gate.model[2].bias.copy_(torch.Tensor(b))
            counters=[]
            h=self.core.cell.register_forward_hook(lambda m,x,y:counters.append(len(y)))
            a,_,p=d.act(self.core,gate,z)
            h.remove()
            np.testing.assert_array_equal(a,i)
            self.assertEqual(sum(counters),int(d.K[i])*len(z))
            np.testing.assert_allclose(p,self.core(z).numpy()[:,i],atol=2e-6,rtol=0)
            self.assertTrue(torch.equal(z,saved))

    def test_exact_budget(self):
        r=d.rng(777773,4)
        n=200
        a=r.integers(3,size=n)
        p=r.random((n,3))
        b,c=d.matched(a,p,r)
        self.assertEqual(b.shape,(128,n))
        for selection in [*b,c]:
            np.testing.assert_array_equal(np.sort(selection),np.sort(a))
        self.assertTrue(np.all(np.diff(c[np.argsort(abs(p[:,0]-.5))])<=0))

    def test_calibration(self):
        y=np.zeros(4)
        p=np.array([[.5,.4,.1],[.5,.4,.1],[.1,.4,.4],[.1,.4,.4]])
        best,low,high=d.controls(p,y)
        self.assertEqual(best,2)
        np.testing.assert_array_equal(d.simple(p,low,high),[2,2,0,0])

    def test_feedback_and_price(self):
        p=np.array([[.2,.25,.25]])
        self.assertAlmostEqual(d.utility(p,np.array([1]))[0,0],.25-.8**2-.01,places=7)
        g=np.array([[.009,.030],[.02,.04],[.06,.02]])
        np.testing.assert_array_equal(d.choose(g,.01),[0,1,1])
        self.assertTrue(np.all(d.choose(g,.002)>=d.choose(g,.05)))

    def test_seeded_replay(self):
        _,a=d.simulate(777774,smoke=True)
        _,b=d.simulate(777774,smoke=True)
        for key in a:
            np.testing.assert_array_equal(a[key],b[key])


if __name__=='__main__':
    unittest.main()
