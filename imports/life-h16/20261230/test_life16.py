"""Causal access tests and strict statistical boundaries for Life-H16."""
from unittest.mock import patch
import unittest
import numpy as np
import life16 as s


class Gate(unittest.TestCase):
    def play(self,gates):
        asked = []
        def ask(key):
            asked.append(key)
            return np.ones(3 if key=='A' else 7)
        def pred(model,x):
            widths = [14,17,21,24,28,17,21,14]
            self.assertEqual(len(x),widths[model])
            return np.asarray(gates.get(model,[.01]),float)
        with patch.object(s,'predict',pred):
            result = s.select(list(range(8)),np.zeros(14),ask)
        return asked,result

    def test_no_access_on_stop(self):
        names,t = self.play({7:[0,-.2],0:[0]})
        self.assertEqual(names,[])
        np.testing.assert_array_equal(t[:3],0)

    def test_only_ordered_evidence(self):
        for gates,expected,final in [
            ({7:[1,1],5:[-.2]},['A'],1),
            ({7:[1,0],5:[1]},['A','T1'],3),
            ({7:[0,1],6:[-1,0]},['T1'],2),
            ({7:[0,1],6:[2,1]},['T1','A'],3),
            ({7:[0,1],6:[1,2]},['T1','T2'],4)]:
            names,t = self.play(gates)
            self.assertEqual(names,expected)
            self.assertEqual(t[1],final)

    def test_stops_on_ties(self):
        np.testing.assert_array_equal(s.decide(np.array([[0,0],[1,1],[-1,-1],[0,2]])),[0,1,0,2])

    def test_no_peeking_at_second_probe(self):
        names,t = self.play({7:[.3,.4],6:[0,0],2:[-1]})
        self.assertEqual(names,['T1'])
        self.assertEqual(t[2],0)

    def test_disjoint_lines(self):
        ids = s.sources('train')+s.sources('test')
        self.assertEqual(len(set(ids)),288)
        self.assertFalse({a for a,_,_ in ids}&{b for _,_,b in ids})
        self.assertEqual(len({(a,i) for a,i,_ in ids}),288)

    def test_train_constant_targets(self):
        x = np.ones((10,8,2))
        m = s.fit(x,np.full((10,8),.6),17)
        np.testing.assert_allclose(s.predict(m,x),.6,rtol=0,atol=1.e-14)


class Physics(unittest.TestCase):
    def setUp(self):
        self.p = s.d0.RNN.new(6,np.random.default_rng(42))
        self.e = s.Experiment(self.p,.12,7,9,1)

    def test_order_does_not_change_direct_evidence(self):
        alt = s.Experiment(self.p,.12,7,9,1)
        self.e.ask('A')
        alt.ask('T1')
        self.e.ask('T1')
        alt.ask('A')
        for k,r in self.e.replies.items():
            np.testing.assert_array_equal(r,alt.replies[k])
        self.assertEqual(self.e.charged,alt.charged)
        self.assertEqual(self.e.charged,s.prices(6)[3])

    def test_exact_rollback_and_independent_retry(self):
        original = s.h.pack(self.p)
        a,b = self.e.ask('T1'),self.e.ask('T2')
        self.assertFalse(np.array_equal(a,b))
        np.testing.assert_array_equal(original,s.h.pack(self.e.copy(0)))
        self.assertEqual(self.e.charged,s.prices(6)[4])

    def test_duplicate_and_out_of_order(self):
        with self.assertRaises(ValueError):
            self.e.ask('T2')
        self.e.ask('T1')
        with self.assertRaises(ValueError):
            self.e.ask('T1')

    def test_growth(self):
        g = self.e.copy(1)
        a = self.e.data(4,51,24)
        self.assertEqual(g.n,9)
        np.testing.assert_allclose(g.forward(a[0])[0],self.p.forward(a[0])[0],rtol=0,atol=1.e-12)
        g.train(a,.1)
        self.assertFalse(np.array_equal(s.h.pack(g),s.h.pack(self.e.copy(1))))
        np.testing.assert_array_equal(self.e.snapshot,s.h.pack(self.p))

    def test_integer_budget_and_first_generation_only(self):
        for n in (3,6,9,12):
            b = s.h.tariff(n+3)*6
            self.assertLessEqual(b+s.RESERVE,3400000)
            for width in (n,n+3):
                self.assertGreaterEqual(((b-s.prices(n))//s.h.tariff(width)).min(),1)
        aa,_ = self.e.deploy(4,1)
        self.assertLess(aa[0,3],6)
        np.testing.assert_array_equal(aa[1:,3],6)
        np.testing.assert_array_equal(self.e.snapshot,s.h.pack(self.p))


class Statistics(unittest.TestCase):
    def test_both_periods(self):
        y = np.zeros((1,1,5,2,6))
        y[0,0,:,0,:] = np.array([2,1,-1,-2,2])[:,None]*s.EPS
        y[0,0,4,0,3:] = 0.
        np.testing.assert_array_equal(s.labels(y),[[[1,0,0,-1,0]]])

    def test_error_bounds(self):
        r = {'benefit':dict(n=100,lines=14,grow=60),'harm':dict(n=100,lines=18,grow=25)}
        self.assertTrue(s.allowed(r))
        r['harm']['grow'] = 26
        self.assertFalse(s.allowed(r))
        r['harm']['grow'] = 0
        r['benefit']['grow'] = 59
        self.assertFalse(s.allowed(r))

    def test_series_and_sign(self):
        x = np.zeros((96,8))
        half = x.copy()
        half[:48] = 4
        stats = s.family(dict(tie=x,win=x+1,bad=x-1,half=half),x)
        self.assertEqual([r['passed'] for r in stats.values()],[False,True,False,False])
        self.assertEqual(stats['tie']['holm'],1.)


if __name__=='__main__':
    unittest.main()
