import unittest
import time2 as x
import numpy as np


class Checks(unittest.TestCase):
    def setUp(self):
        x.torch.set_num_threads(1)
        x.torch.manual_seed(9701)
        self.model=x.network().eval()

    def test_information_barrier(self):
        seed=9719
        n=29
        for p in (3,7):
            old,new,s,phase,bits=x.draw(seed,p,n,False)
            a,raw=x.play(seed,p,bits,self.model)
            self.assertTrue(np.all(old!=new))
            self.assertEqual(a.shape,(7,4,n,16))
            self.assertTrue((a%8<p).all())
            self.assertTrue((bits[2:,np.arange(n),s]==0).all())
            for j in range(len(x.POLICY)):
                selected=np.take_along_axis(bits,(a[j]%8)[...,None],axis=-1)[...,0]
                np.testing.assert_array_equal(selected,a[j]//8)
                changed=bits^((a[j]%8)[...,None]!=np.arange(p))
                again=x.play(seed,p,changed,self.model)[0][j]
                np.testing.assert_array_equal(again,a[j])
            changed=bits.copy()
            changed[:,:,4:]=~changed[:,:,4:]
            again=x.play(seed,p,changed,self.model)[0]
            np.testing.assert_array_equal(again[:,:,:,:5]%8,a[:,:,:,:5]%8)

    def test_readouts(self):
        actions=np.array([[2,2,2,0,1,1],[1,1,1,0,1,1]])
        obs=np.array([[1,1,1,0,1,0],[1,1,1,0,1,0]],bool)
        l,r,_=x.candidates(3,actions,obs)
        np.testing.assert_array_equal(r,[1,1])
        np.testing.assert_array_equal(l,[2,1])
        l,u=x.proposal(4,np.array([[0,1,2]]),np.array([[True,False,True]]))
        np.testing.assert_array_equal(l,[0])
        z=np.array([.8*.97*.03,.03*.2*.03,.03*.97*.8,.03*.97*.03])
        np.testing.assert_allclose(z/z.sum(),u[0])

    def test_train_data(self):
        f,choice,y,trace=x.training_rollout(9710,4,50)
        keep=trace<32
        self.assertEqual(len(f),keep.sum())
        np.testing.assert_array_equal(choice,(trace[keep]//16)%2)
        np.testing.assert_array_equal(y,(trace[keep]//8)%2)
        bits=x.draw(9710,4,50,True)[-1][0]
        np.testing.assert_array_equal((trace//8)%2,np.take_along_axis(bits,(trace%8)[...,None],axis=-1)[...,0])

    def test_alignment(self):
        raws=[]
        for p in x.PERIODS:
            z=x.exam(9771,p,64,self.model)
            a,y,l,r,new,old,prior=x.windows(z)
            for i,t in enumerate(z['onset'].astype(int)):
                np.testing.assert_array_equal(z['trace'][:,:,i,t:t+6]%8,a[:,:,i])
                np.testing.assert_array_equal(z['trace'][:,:,i,t-1:t+5]%8,prior[:,:,i])
                self.assertTrue((y[1,i]==new[i]).all())
                self.assertTrue((y[0,i]==old[i]).all())
                self.assertTrue(((a[0,:,i]==l[:,i])|(a[0,:,i]==r[:,i])).all())
            raws.append(z)
        metrics,d=x.analyze(9771,'3-5',raws[:3])
        self.assertEqual(len(metrics),28)
        self.assertAlmostEqual(d['long_gain'],metrics[1]['hit']-metrics[5]['hit'])


if __name__=='__main__':
    unittest.main()
