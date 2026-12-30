import unittest
import torch
import numpy as np
import time3 as x


class TestProbes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(883312)
        torch.set_num_threads(1)
        cls.m=x.network().eval()

    def test_features(self):
        a=np.array([[2,2,2,0,1,1],[1,1,1,0,1,1]])
        b=np.array([[1,1,1,0,1,0],[1,1,1,0,1,0]],bool)
        feat,l,r=x.features(3,a,b)
        np.testing.assert_array_equal(r,[1,1])
        np.testing.assert_array_equal(l,[2,1])
        np.testing.assert_allclose(feat[:,:,:2].sum(1),1)
        self.assertEqual(feat.shape,(2,3,29))
        _,u,*_=x.proposal(4,np.array([[0,1,2]]),np.array([[True,False,True]]))
        z=np.array([.8*.97*.03,.03*.2*.03,.03*.97*.8,.03*.97*.03])
        np.testing.assert_allclose(z/z.sum(),u[0])

    def test_inaccessible_bits(self):
        seed=883398
        for p in (3,7):
            bits=x.draw(seed,p,23,False)[-1]
            raw,_=x.play(seed,p,bits,self.m)
            future=bits.copy()
            future[:,:,4:]=~future[:,:,4:]
            again=x.play(seed,p,future,self.m)[0]
            np.testing.assert_array_equal(again[:,:,:,:5]%8,raw[:,:,:,:5]%8)
            for i,trace in enumerate(raw):
                a=trace%8
                np.testing.assert_array_equal(trace//8,np.take_along_axis(bits,a[...,None],-1)[...,0])
                # Intervene on every counterfactual signal and leave only actual feedback intact.
                changed=bits^((a[...,None])!=np.arange(p))
                np.testing.assert_array_equal(x.play(seed,p,changed,self.m)[0][i],trace)

    def test_training(self):
        p,n,seed=5,27,989712
        f,y,raw=x.rollout(seed,p,n)
        a,b=raw%8,raw//8
        self.assertEqual(f.shape,(n*16,29))
        np.testing.assert_array_equal(y,b.ravel())
        truth=x.draw(seed,p,n,True)[-1][0]
        np.testing.assert_array_equal(b,np.take_along_axis(truth,a[...,None],-1)[...,0])
        for t in range(16):
            expected=x.features(p,a[:,:t],b[:,:t].astype(bool))[0][np.arange(n),a[:,t]]
            np.testing.assert_array_equal(f[t::16],expected)

    def test_intervention(self):
        # Fabricated L=R=0. First outside event in S..S+3 at different times or missing.
        n,p=5,4
        s=np.array([6,8,7,9,10])
        a=np.zeros((n,16),np.uint8)
        row=np.arange(4)
        t=s[:4]+row
        a[row,t]=1
        b=np.zeros((n,16,p),bool)
        b[row,t,1]=[True,False,True,False]
        tr=a+8*np.take_along_axis(b,a[:,:,None],-1)[...,0]
        d=x.intervene(p,b,self.m,s,tr,np.zeros_like(a))
        np.testing.assert_array_equal(d['at'],[*t,-1])
        np.testing.assert_array_equal(d['donor'],[3,0,1,2,-1])
        np.testing.assert_array_equal(d['shadow'][0,:4,0],[1,9,1,9])
        np.testing.assert_array_equal(d['shadow'][1,:4,0],0)
        np.testing.assert_array_equal(d['shadow'][:,-1],255)

    def test_extraction(self):
        seed=910001
        d=x.exam(seed,4,50,self.m)
        hits,out,both,diff,shadow,lost=x.extract(d)
        for i,s in enumerate(d['onset'].astype(int)):
            sl=slice(s,s+6)
            a=d['trace'][:,:,i,sl]%8
            np.testing.assert_array_equal(hits[:,:,i],a==d['truth'][:,i,sl])
            l=d['memory'][:,i,sl]%8
            r=d['memory'][:,i,sl]//8%8
            np.testing.assert_array_equal(out[:,i],(a[0]!=l)&(a[0]!=r))
            np.testing.assert_array_equal(diff[:,i],l!=r)
            np.testing.assert_array_equal(both[:,i],(l!=d['truth'][:,i,sl])&(r!=d['truth'][:,i,sl]))
            if d['at'][i]>=0:
                self.assertEqual(d['at'][i],s+out[1,i,:4].argmax())
            else:
                self.assertFalse(out[1,i,:4].any())
        self.assertEqual(shadow.shape[1],len(lost))


if __name__=='__main__':
    unittest.main()
