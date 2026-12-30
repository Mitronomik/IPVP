import unittest
import numpy as np
from d0 import RNN, world, run

class Tests(unittest.TestCase):
    def test_growth(self):
        rng=np.random.default_rng(99)
        a=RNN.new(3,rng);X,Y=world(rng,64,1)
        b=a.grow(3,rng,12)
        p,h=a.forward(X);q,H=b.forward(X)
        self.assertEqual((b.A.shape,b.B.shape,b.C.shape),((6,4),(6,6),(2,6)))
        self.assertGreater(b.params,a.params)
        np.testing.assert_allclose(p,q,rtol=0,atol=1e-12)
        np.testing.assert_allclose(h,H[:,:,:3],rtol=0,atol=1e-12)
        pp,_=a.forward(X[:,:1],h[:,-1])
        qq,_=b.forward(X[:,:1],np.pad(h[:,-1],((0,0),(0,3))))
        np.testing.assert_allclose(pp,qq,rtol=0,atol=1e-12)
        self.assertTrue(np.all(b.C[:,3:]==0))
        b.train((X,Y))
        self.assertTrue(np.any(b.C[:,3:]!=0))
        with self.assertRaises(ValueError): b.grow(7,rng,12)
        self.assertEqual(b.grow(13,rng).n,19)
        c=RNN.from_serial(b.serial())
        np.testing.assert_array_equal(b.forward(X)[0],c.forward(X)[0])

    def test_gradient(self):
        rng=np.random.default_rng(101)
        a=RNN.new(3,rng);d=world(rng,4,1,steps=4)
        g=a.grad(d)
        for w,gg in zip(a.arrays(),g):
            for idx in np.ndindex(w.shape):
                x=w[idx]; eps=1e-6
                w[idx]=x+eps; hi=a.loss(d)
                w[idx]=x-eps; lo=a.loss(d)
                w[idx]=x
                self.assertAlmostEqual(float(gg[idx]),(hi-lo)/(2*eps),places=7)

    def test_repeat(self):
        a=run(0,"grow3"); b=run(0,"grow3")
        self.assertEqual(a,b)
        assert all(t["units"]<=12 for t in a["trace"])
        for t in a["trace"]:
            if t["growth"] is not None:
                assert t["growth"]["invariance_max"] < 1e-12

if __name__=="__main__":unittest.main()
