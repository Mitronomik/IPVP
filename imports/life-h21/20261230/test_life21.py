import unittest
from pathlib import Path
import numpy as np
import life21 as life
from audit21 import inspect

eq = np.testing.assert_array_equal
ROOT = Path(__file__).resolve().parent/'results'


class Life(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = life.load(ROOT/'test.npz')
        cls.w = {k[6:]:v for k,v in life.load(ROOT/'models.npz').items() if k.startswith('final_')}

    def test_paired_worlds(self):
        for name,(seed,lo,hi) in life.PARTS.items():
            d = life.load(ROOT/(name+'.npz'))
            for key,arr in life.history(128,seed,lo,hi,False).items():
                eq(arr,d[key])
            for i,(a,b) in enumerate(d['bounds']):
                for x,y,end in ((0,1,b),(1,2,a)):
                    np.testing.assert_allclose(d['scores'][i,x,:end],d['scores'][i,y,:end],atol=2.e-16,rtol=0.)
                    eq(d['route'][i,x,:end,0],d['route'][i,y,:end,0])
                for key in ('cue','selected'):
                    eq(d[key][i,0,:b],d[key][i,1,:b])
                    eq(d[key][i,1,:a],d[key][i,2,:a])

    def test_hidden(self):
        safe = {k:self.d[k] for k in ('width','alarm','sigma','loc','cue','loss','proposal','diag')}
        r = life.play(safe,self.w,'full',0)
        eq(r['scores'],self.d['scores'])
        eq(r['route'],self.d['route'][...,0])

    def test_future(self):
        d = self.d
        z = {k:v.copy() for k,v in d.items()}
        for k in ('loss','alarm','sigma','cue','proposal','diag'):
            if k in ('cue','proposal'):
                z[k][:,:,24:] = d[k][::-1,:,24:]
            else:
                z[k][:,24:] = d[k][::-1,24:]
        eq(life.play(z,self.w,'full',0)['route'][:,:,:24],d['route'][:,:,:24,0])

    def test_no_current_loss(self):
        z = self.d['loss'].copy()
        z[:,5] += 10
        r = life.play(dict(self.d,loss=z),self.w,'full',0)
        eq(r['scores'][:,:,:6],self.d['scores'][:,:,:6])
        self.assertTrue((r['scores'][:,:,6]!=self.d['scores'][:,:,6]).any())

    def test_unchosen_probes(self):
        d = self.d
        q = d['route'][:,0,:,0]
        p = d['proposal'].copy()
        p[:,0] = np.where(q[...,None]==np.arange(5),p[:,0],-1)
        diag = np.where(q[...,None]==np.arange(2,5),d['diag'],-1)
        r = life.play(dict(d,proposal=p,diag=diag),self.w,'full',0)
        eq(r['scores'][:,0],d['scores'][:,0])
        eq(r['action'][:,0],d['action'][:,0,:,0])

    def test_carry(self):
        p = np.full_like(self.d['proposal'],-1)
        p[:,:,0,3] = 8
        r = life.play(dict(self.d,proposal=p),self.w,'reverse',0)
        eq(r['action'],8)
        fee = r['J']-self.d['loss'][:,None,:,8]-.0006*(r['route']>=2)
        np.testing.assert_allclose(fee[:,:,0],.00025,atol=2.e-15)
        np.testing.assert_allclose(fee[:,:,1:],0,atol=2.e-15)

    def test_cap(self):
        d = self.d
        mask = (d['route']>=2).sum(axis=2)
        self.assertLessEqual(mask.max(),16)
        eq(mask[...,4:9],16)
        for j in (9,10,11,12):
            eq(mask[...,j],mask[...,0])

    def test_disabled(self):
        x = self.d['route']
        eq(x[:,:,0,1],0)
        eq(x[:,:,1:,1],1)
        self.assertFalse((x[...,2]==1).any())
        eq(self.d['action'][...,3],0)

    def test_order(self):
        old,values,legal = inspect(self.d)
        self.assertFalse(legal[:,:,0,1].any())
        eq(self.d['proposal'][:,:,0,1],-1)
        eq(old[:,:,0],0)
        self.assertTrue((values>=0).all())

    def test_broken_ledger(self):
        z = self.d['J'].copy()
        z[0,0,0,0] += .00025
        with self.assertRaises(AssertionError):
            inspect(dict(self.d,J=z))

    def test_training_separation(self):
        tr = life.load(ROOT/'train.npz')
        a = life.load(ROOT/'test.npz')
        b = life.load(ROOT/'confirm.npz')
        all_seeds = np.concatenate([d['seeds'] for d in (tr,a,b)])
        self.assertEqual(len(np.unique(all_seeds,axis=0)),832+256)


if __name__=='__main__':
    unittest.main()
