import unittest
import numpy as np
import life19 as l
import audit19 as audit


class Maps(unittest.TestCase):
    def setUp(self):
        self.e = l.Env((999991,1))
        self.w = audit.load(l.HERE/'results','models')
        self.f = l.features(self.e,self.e.start,0,np.zeros(8))

    def model(self,mode):
        prefix = mode+'_0_'
        return {k[len(prefix):]:v for k,v in self.w.items() if k.startswith(prefix)}

    def test_graph_coordinates(self):
        f = self.f
        p = np.random.default_rng(42).permutation(9)
        new = {**f,'node':f['node'][p],'edge':f['edge'][p][:,p]}
        for mode in ('full','nodes','scalar'):
            a = self.model(mode)
            np.testing.assert_allclose(l.predict(f,a,mode),l.predict(new,a,mode),atol=1.e-13)

    def test_graph_hidden(self):
        z = {**self.f,'node':self.f['node']*2,'edge':self.f['edge']*-.5}
        w = self.model('scalar')
        np.testing.assert_array_equal(l.predict(z,w,'scalar'),l.predict(self.f,w,'scalar'))

    def test_no_edges(self):
        z = {**self.f,'edge':np.ones_like(self.f['edge'])}
        w = self.model('nodes')
        np.testing.assert_array_equal(l.predict(z,w,'nodes'),l.predict(self.f,w,'nodes'))

    def test_no_world(self):
        z = {**self.f,'world':np.zeros(12)}
        w = self.model('noworld')
        np.testing.assert_array_equal(l.predict(z,w,'noworld'),l.predict(self.f,w,'noworld'))

    def test_motor_controls(self):
        z,world,emb = np.ones(8),np.ones(12),np.ones(8)
        fn = l.motion_inputs
        np.testing.assert_array_equal(fn(z,world,emb,'blank'),fn(z,-world,emb,'blank'))
        np.testing.assert_array_equal(fn(z,world,emb,'nograph'),fn(z,world,-emb,'nograph'))
        alt = np.r_[z[:6],-z[6:]]
        np.testing.assert_array_equal(fn(z,world,emb,'nod0'),fn(alt,world,-emb,'nod0'))

    def test_rotation(self):
        z = np.arange(10).reshape(5,2)
        for k in range(4):
            np.testing.assert_array_equal(l.rotate(l.rotate(z,k),(-k)%4),z)

    def test_dynamics(self):
        for t in range(4):
            x,y = self.e.sample(t,999,14)
            rng = self.e.rng(t,999)
            p = rng.uniform(-.85,.85,(14,2))
            v = rng.uniform(-.6,.6,(14,2))
            for j in range(10):
                np.testing.assert_array_equal(p,x[:,j,:2])
                p,v = self.e.step(t,p,v,x[:,j,2:])
                np.testing.assert_array_equal(p,y[:,j])

    def test_function_preserved(self):
        x,_ = self.e.sample(1,933,20)
        m = self.e.start
        g = self.e.branch(m,1,1)
        self.assertEqual(g.n,m.n+3)
        np.testing.assert_allclose(m.forward(x)[0],g.forward(x)[0],atol=1.e-14)

    def test_pair_isolated(self):
        original = l.h.pack(self.e.start)
        l.grid(self.e,self.e.start,0,True)
        np.testing.assert_array_equal(l.h.pack(self.e.start),original)

    def test_logged_labels_isolated(self):
        d = {**audit.load(l.HERE/'results','cal'),**audit.load(l.HERE/'results','cal-graph')}
        _,old = l.targets(d,True)
        for i,j in np.ndindex(128,4):
            a,b = int(d['route'][i,j]==2),d['act'][i,j]
            keep = d['panel'][i,j,a,b].copy()
            d['panel'][i,j] = -999.
            d['panel'][i,j,a,b] = keep
        _,new = l.targets(d,True)
        np.testing.assert_array_equal(new,old)

    def test_billing_tamper(self):
        d = audit.load(l.HERE/'results','confirm')
        d['ledger'][0,0,0,0,2] += 1
        with self.assertRaises(AssertionError):
            audit.check_bill(d['log'],d['ledger'])

    def test_counts(self):
        ids = [(s,i) for a,n in l.PARTS.values() for s in range(a,a+4) for i in range(n)]
        self.assertEqual(len(set(ids)),1216)


if __name__=='__main__':
    unittest.main()
