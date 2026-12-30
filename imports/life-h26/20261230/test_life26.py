import unittest
from pathlib import Path
import numpy as np
import life26 as m

ROOT = Path(__file__).resolve().parent


class Fixed:
    def select(self,mode,scores,*args):
        return scores.argmin(1)


class Menu(unittest.TestCase):
    def test_mask(self):
        p = np.zeros((3,3,4,3,3))
        d = np.arange(3)
        for tag in ('closed','full','h25'):
            q,_ = m.select(Fixed(),tag,p,np.zeros((3,3)),d,0,d,d)
            np.testing.assert_array_equal(q,[1,0,0] if tag=='closed' else [0]*3)

    def test_targeted_mass(self):
        p = np.zeros((1,3,4,3,3))
        p[:,:,1,0,0] = .5
        p[:,:,3,0,0] = .5
        p[:,1,3,0] = [0,.5,0]
        q,s = m.select(Fixed(),'full',p,np.zeros((1,3)),None,0,None,None)
        np.testing.assert_allclose(s,[[.002,0,.002]])
        self.assertEqual(q.item(),1)

    def test_randomization(self):
        for name,(seed,*_) in m.PANELS.items():
            d = dict(np.load(ROOT/'results'/(name+'.npz'),allow_pickle=False))
            perm = m.permutation(128,seed)
            np.testing.assert_array_equal(d['offers'],perm[...,:2])
            np.testing.assert_array_equal(d['missing'],perm[...,2])
            self.assertTrue((d['missing']!=d['check'][...,12]).all())
            self.assertEqual(len(set(map(tuple,perm.reshape(-1,3)))),6)

    def test_new_starts(self):
        b = [v.tobytes() for p in m.PANELS for v in np.load(ROOT/'results'/(p+'-physical.npz'))['start']]
        self.assertEqual(len(set(b)),256)

    def test_forks(self):
        for name in m.PANELS:
            d = dict(np.load(ROOT/'results'/(name+'.npz'),allow_pickle=False))
            q = d['check'][...,0]
            for k in ('verdict','J'):
                z = np.take_along_axis(d['fork_'+k],q[...,None],axis=-1)[...,0]
                np.testing.assert_array_equal(z,d[k][...,0])
            self.assertTrue(np.allclose(d['posterior'].sum(3),1.))
