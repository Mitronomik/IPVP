from unittest import TestCase
import numpy as np
import route4 as r


class Check(TestCase):
    def test_labels(self):
        y=r.labels(np.array([[.2,-.01],[1.e-11,0.]]))
        np.testing.assert_allclose(y,np.array([[[.1,0.,1.,0.],[0.,.01,0.,1.]],
                                                [[1.e-11,0.,0.,0.],[0.,0.,0.,0.]]]))
        out=r.bound(np.array([[.4,-.01,.8,.8],[.1,0.,.2,.9]]),np.array([True,False]))
        np.testing.assert_allclose(out,[[.1,0.,.5,.5],[0.,0.,0.,0.]])

    def test_value_equivalence(self):
        g=r.v.rng(777,44)
        x=g.normal(size=(120,34))
        y=g.uniform(0.,.3,(120,3))
        m=r.Heads(1333)
        ids=np.tile(np.array([[0,1,2],[0,2,3],[0,4,3]]),(120,1,1))
        m.train(x,y,ids,g.permutation(120))
        np.testing.assert_allclose(m.split[:,[0,4]]-m.split[:,[1,5]],m.weights[:,:2],atol=1.e-12)
        self.assertTrue(np.all(r.changed(ids)))
        self.assertFalse(r.changed(np.array([[0,1,2],[2,1,0],[1,0,2]])).any())

    def test_smoke(self):
        r.verify_sources()
        z=r.v.stack([r.life(seed,0) for seed in (116201,117201,118201)])
        a=r.aggregate(z)
        self.assertEqual(len(a['panels']),3)
        rank,m=r.restore(z,0)
        words=z['books'][0,5].tolist()
        seed=int(z['seeds'][0,5])
        (kind,truth,x,y,target)=r.v.world(seed,words,True)[0][0]
        self.assertRaises(ValueError,r.deploy,words,x,y,rank,m,.003)
        idx,g,price=r.deploy(words,x[:48],y[:48],rank,m,.003)
        self.assertEqual(idx,z['decision'][0,0,0,1,0])
        self.assertEqual(price,z['cost'][0,0,0,idx])
        self.assertEqual(np.mean((g.predict(x[64:])-target)**2),z['mse'][0,0,0,idx])
