"""Small, non-registered streams for B-depth-02."""
import unittest
from unittest.mock import patch
import numpy as np
import depth2 as d


class DepthTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d.prev.setup()
        cls.core,_=d.load_core(42001)

    def test_strict_history(self):
        r=d.rng(91775,1)
        p=r.random((4,80))
        y=r.integers(2,size=p.shape)
        h=d.histories(p,y)
        for t in (0,1,6,12,17,79):
            y2=y.copy()
            y2[:,t:]=1-y2[:,t:]
            np.testing.assert_array_equal(h[:,:t+1],d.histories(p,y2)[:,:t+1])
            for i,k in enumerate((4,12)):
                err=(p[:,max(t-k,0):t]-y[:,max(t-k,0):t])**2
                expected=.25-err.mean(1) if t else np.zeros(len(y))
                np.testing.assert_allclose(h[:,t,2*i],expected,atol=1e-7)
                np.testing.assert_allclose(h[:,t,2*i+1],min(k,t)/k)

    def test_identical_twins(self):
        x,cuts,ys=d.worlds(91776,11,8)
        p=d.raw_forecasts(self.core,x)
        h={k:d.histories(p[...,0],v) for k,v in ys.items()}
        for i,(start,end) in enumerate(cuts):
            for mode,t in [('never',start),('lasting',end)]:
                np.testing.assert_array_equal(ys['switch'][i,:t],ys[mode][i,:t])
                np.testing.assert_array_equal(h['switch'][i,:t+1],h[mode][i,:t+1])

    def test_panel_boundaries(self):
        for stage in (11,12):
            x,cuts,ys=d.worlds(91777,stage,500)
            self.assertTrue(np.all(cuts[:,1]<=62))
            self.assertTrue(np.all((cuts[:,0]>=18)&(cuts[:,0]<=28)))
            self.assertTrue(np.all(np.diff(cuts,axis=1)>=22))
            masks=d.windows(cuts)
            union=sum(mask.astype(int) for name,mask in masks.items() if name!='all')
            self.assertTrue(np.all(union<=1))
            self.assertTrue(np.all(union.sum(1)==40))
            self.assertTrue(np.all(abs(x[...,4:8])<=x[...,:4]))

    def test_forced_budget_and_response(self):
        x,_=d.worlds(91778,1,4)
        h=np.zeros_like(x[...,:4],dtype=np.float32)
        p=d.raw_forecasts(self.core,x)
        for first,second,expected in [(-.1,.1,1),(.1,-.1,2),(.1,.1,4)]:
            last=d.mlp(14,1).requires_grad_(False)
            start=d.mlp(13,3).requires_grad_(False)
            for net in (last,start):
                for v in net.parameters():
                    v.zero_()
            last[2].bias.fill_(second)
            start[2].bias[0]=first
            calls=[]
            hook=self.core.cell.register_forward_hook(lambda m,x,y:calls.append(len(y)))
            ids,once,used=d.act(self.core,(last,start),x,h,'seq')
            hook.remove()
            np.testing.assert_array_equal(d.K[ids],expected)
            self.assertEqual(sum(calls),expected*4*d.TICKS)
            np.testing.assert_allclose(used,d.get(p,ids),rtol=0,atol=2e-6)

    def test_hidden_and_blind(self):
        x,y=d.worlds(91779,2,2)
        p=d.raw_forecasts(self.core,x)
        h=d.histories(p[...,0],y)
        f=d.features(x,p[...,0],h,True)
        np.testing.assert_array_equal(f,d.features(x,p[...,0],h+10,True))
        np.testing.assert_array_equal(d.more(f,p[...,1],True),d.more(f,p[...,1]+.5,True))

    def test_lottery(self):
        a=d.rng(91780,1).integers(3,size=(7,80))
        v=np.tile([1,2,4],(*a.shape,1))
        x,y=d.lottery(91780,21,a,v)
        np.testing.assert_array_equal(x,y)
        np.testing.assert_array_equal(y.sum(1),d.K[a].sum(1))

    def test_tiny_replay(self):
        with patch.object(d,'load_core',return_value=(self.core,'old')):
            r,a=d.line(91781,small=True)
            z,b=d.line(91781,small=True)
            self.assertEqual(r,z)
            for k,v in a.items():
                np.testing.assert_array_equal(v,b[k])


if __name__=='__main__':
    unittest.main()
