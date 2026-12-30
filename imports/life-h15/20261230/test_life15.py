"""Boundary tests on constructed data; see check_states.py for archived RNN checks."""
import unittest
import numpy as np
import life15 as h
import matched15 as m


class Design(unittest.TestCase):
    def test_streams(self):
        blocks = [np.array(h.sources(p)) for p in ('calibration','train','test')]
        self.assertEqual(list(map(len,blocks)),[24,96,48])
        all_rows = np.concatenate(blocks)
        self.assertEqual(len(set(map(tuple,all_rows))),168)
        self.assertFalse(set(all_rows[:,0])&set(all_rows[:,2]))
        self.assertEqual(len(set(zip(*all_rows[:,[1,2]].T))),168)

    def test_no_ceiling(self):
        for n in (3,6,9,12):
            p = h.d0.RNN.new(n,np.random.default_rng(n))
            q = p.grow(3,np.random.default_rng(n+1),cap=15)
            self.assertEqual(q.n,p.n+3)
            probe = h.d0.world(np.random.default_rng(n),4,1)[0]
            np.testing.assert_allclose(q.forward(probe)[0],p.forward(probe)[0],atol=1.e-12)
            self.assertEqual(len(h.pack(q)),332)
            self.assertLess(h.tariff(q.n)*6+h.RESERVE,h.CAP)
            for fee in h.FEE[:3]:
                credit = h.tariff(q.n)*6-fee
                self.assertGreaterEqual(credit//h.tariff(n),6)

    def test_copy_and_temporal_input(self):
        rng = np.random.default_rng(42)
        p = h.d0.RNN.new(3,rng)
        old = h.pack(p)
        obs = [h.d0.world(rng,48,w) for w in (0,0,1)]
        x,q = h.prepare(p,.06,obs,h.d0.split(obs[0],36,40))
        np.testing.assert_array_equal(old,h.pack(p))
        self.assertTrue(np.any(h.pack(q)!=old))
        self.assertEqual(x.shape,(14,))
        for v in x[5::4]:
            self.assertTrue(0<=v<=1)

    def test_ledger(self):
        z = np.zeros((1,5,4,6))
        d = dict(current=z+1,old=z,mac=z)
        v = h.cost(d)
        np.testing.assert_allclose(v[...,0],.8+h.RESERVE*h.PRICE)
        np.testing.assert_array_equal(v[...,1:],.8)
        np.testing.assert_array_equal(d['mac'],0)

    def test_strict_boundary(self):
        z = np.zeros((1,5,4,6))
        for i,k in enumerate([2,1,-1,-2]):
            z[0,i,:3] = k*h.EPS
        z[0,4,:3,:3] = 4*h.EPS
        np.testing.assert_array_equal(h.labels(z),[[1,0,0,-1,0]])
        np.testing.assert_array_equal(h.labels(z,z[:,:,:3]-1.),-1)

    def test_periods_use_separate_minima(self):
        z = np.ones((1,1,4,6))
        z[:,:,0,:3] -= .2
        z[:,:,1,3:] -= .4
        z[:,:,3,:] -= .25
        self.assertEqual(h.labels(z).item(),0)

    def test_coverage_counts_unique_lines(self):
        a = np.zeros((24,5),int)
        a[:2] = 1
        a[4:8] = -1
        self.assertFalse(h.coverage(a,8)['passed'])
        a[2:4] = 1
        self.assertTrue(h.coverage(a,8)['passed'])

    def test_conditional_equal_line_weight(self):
        a = np.zeros((48,5),bool)
        a[0] = True
        mask = a.copy()
        mask[1,0] = True
        result = h.estimate(h.fraction(a,mask))
        self.assertEqual(result['n'],2)
        self.assertEqual(result['mean'],0)
        self.assertIsNone(result['series'][1])

    def test_holm_series_and_no_events(self):
        fam = h.family(dict(no=np.full(48,np.nan),win=np.ones(48),ties=np.zeros(48),
                            one=np.repeat([1.,0.,0.],16)))
        self.assertEqual([x['passed'] for x in fam.values()],[False,True,False,False])
        self.assertEqual(fam['ties']['p'],1.)

    def test_matching_history_and_no_identifiers(self):
        rng = np.random.default_rng(42)
        x = rng.random((96,5,14))
        x[:,4] = x[:,1]
        z = rng.random((96,5,4,6))
        model = h.fit(dict(x=x,current=z,old=z,mac=z))
        act = h.policy(model,x,0)
        np.testing.assert_array_equal(act['net'][:,1],act['net'][:,4])
        np.testing.assert_allclose(h.predict(model,x[:,::-1]),act['pred'][:,:,::-1],rtol=0,atol=1.e-14)
        self.assertTrue(np.all(act['no_grow']<3))

    def test_menu_repricing(self):
        x = np.ones((2,5,14))
        y = np.broadcast_to(np.arange(7)[None,None,:,None],(2,5,7,6))
        data = dict(x=x,current=y,old=y,mac=y)
        d = m.menu(data,m.BUDGET,True)
        np.testing.assert_array_equal(d['old'][0,0,:,0],[4,5,6,3])
        np.testing.assert_array_equal(d['x'][...,2:],0)
        np.testing.assert_array_equal(x,1)

    def test_matched_family(self):
        contrasts = dict(a=np.ones((72,5)),b=np.zeros((72,5)),c=-np.ones((72,5)))
        tests = m.estimates(contrasts)
        self.assertEqual([q['passed'] for q in tests.values()],[True,False,False])


if __name__=='__main__':
    unittest.main()
