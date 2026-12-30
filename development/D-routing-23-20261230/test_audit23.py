"""Cross-check the independent D-routing audit on random toy paths."""
import unittest
import numpy as np
from test_route23 import dummy
from audit23 import check
from route23 import analyze


def noisy(panel='confirm',seed=23):
    d = dummy(panel)
    rng = np.random.default_rng(seed)
    q = d['route']
    p = d['proposal']
    # Preserve the shared histories. Allow different choices after the first feedback.
    e = d['cause'].shape
    p[...,1] = rng.choice([1,2,3,7,8],size=(128,1,48))
    p[:,:,0,1] = -1
    faulty = d['cause']!=-1
    p[faulty,2:] = rng.choice([-1,1,2,3,7,8],size=(faulty.sum(),3))
    d['loss'][:] = rng.random((128,1,48,1))
    d['loss'][faulty] = rng.random((faulty.sum(),9))
    for j in (0,1,2,3,6,8,9,10):
        r = rng.integers(0,5,size=e)
        r[:,:,0] = 0
        r[(r>=2).cumsum(2)>16] = 1
        r[:,2:4] = r[:,1:2]
        for i,s in enumerate(d['switch']):
            r[i,4:6,:s+1] = r[i,1,:s+1]
            r[i,9,:s+1] = r[i,8,:s+1]
        r[(r>=2).cumsum(2)>16] = 1
        q[...,j] = r
    active = np.zeros_like(q[:,:,0])
    for t in range(48):
        offer = np.take_along_axis(p[:,:,t],q[:,:,t],axis=-1)
        y = np.where(offer<0,active,offer)
        d['action'][:,:,t] = y
        mse = np.take_along_axis(d['loss'][:,:,t],y,axis=-1)
        d['J'][:,:,t] = mse+.0006*(q[:,:,t]>=2)+.00025*(active!=y)
        active = y
    return d


class TestAudit(unittest.TestCase):
    def test_unrelated_choices(self):
        d = noisy()
        s,v = analyze(d,'confirm')
        check(d,v,s)
        v['delay'][0,0,0] += 1
        with self.assertRaises(AssertionError):
            check(d,v,s)

    def test_tied_controls(self):
        d = dummy()
        s,v = analyze(d,'test')
        check(d,v,s)
        s['controls']['delay_rare']['passed'] = False
        with self.assertRaises(AssertionError):
            check(d,v,s)


if __name__=='__main__':
    unittest.main()
