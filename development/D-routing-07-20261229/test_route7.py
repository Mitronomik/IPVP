from itertools import combinations
from unittest import TestCase
import numpy as np
import route7 as r


class Replication(TestCase):
    def test_match_exact(self):
        cost = np.array([[[[2, 5, 6], [3, 6, 8], [5, 8, 8], [4, 7, 9], [1, 4, 6]]]])
        mse = np.array([[[[1.,3.,1.],[6.,1.,1.],[5.,4.,1.],[5.,3.,1.],[0.,1.,2.]]]])
        kind = np.array([[[1,1,1,1,2]]])
        base = np.zeros_like(kind)
        candidate = np.ones_like(kind)
        sel = np.array([[[1,0,1,0,1]]])
        fraction, best, _ = r.match(kind, cost, mse, base, candidate, sel)
        choices = []
        for pair in combinations(range(4), 2):
            idx = np.array([int(i in pair) for i in range(4)]+[1]).reshape(kind.shape)
            self.assertEqual(r.take(cost,idx).sum(), r.take(cost,sel).sum())
            choices.append(r.take(mse,idx))
        np.testing.assert_array_equal(np.mean(choices, axis=0),
                                      fraction*mse[...,1]+(1-fraction)*mse[...,0])
        self.assertEqual(min(x.sum() for x in choices), r.take(mse,best.astype(int)).sum())

    def test_strict_cutoff(self):
        q = dict(ci95=[0.,.1],wins=3)
        self.assertFalse(r.passes(q))
        self.assertFalse(r.passes(dict(ci95=[.001,.1],wins=1)))
        self.assertTrue(r.passes(dict(ci95=[.001,.1],wins=2)))

    def test_stratified(self):
        gain = np.repeat(np.array([-1., 3., 4.]), 3)
        result = r.reporter(9)(gain[:,None])
        self.assertEqual(result['ci95'],[2.,2.])
        self.assertEqual(result['wins'],2)

    def test_orientation_threshold_and_equal_menus(self):
        ids = np.array([[0,1,2],[0,2,3],[0,3,4]])
        cost = np.zeros(3, dtype=int)
        for i,j,k in [(0,1,0),(0,2,1),(1,2,2)]:
            gains = np.zeros(3)
            gains[k] = .00025
            self.assertEqual(r.challenge(i,ids,cost,0,gains),(i,j))
            gains[k] *= 2
            self.assertEqual(r.challenge(i,ids,cost,0,gains),(j,j))
            self.assertEqual(r.challenge(j,ids,cost,0,-gains),(i,i))
        duplicate = ids[0,np.array([[0,1,2],[1,2,0],[1,0,2]])]
        self.assertFalse(r.distinct(duplicate).any())
        self.assertEqual(r.challenge(2,duplicate,cost,0,-np.ones(3)),(2,2))

    def test_empty_fit_and_constant(self):
        from types import SimpleNamespace
        ids = np.array([[0,1,2],[0,1,2],[0,2,3]])
        h = np.ones((4,1))
        ys = np.array([[0.,0.,0.],[0.,0.,.04],[0.,0.,0.],[0.,0.,0.]])
        m = SimpleNamespace()
        r.train_pairwise(m, 1, h, np.stack([ids]*4), ys)
        np.testing.assert_array_equal(m.frequency,[0.,.25,.25])
        for a in m.gate, m.control:
            np.testing.assert_array_equal(a[0],m.frequency)
        np.testing.assert_allclose(m.effect[0],[0.,-.04,-.04])

    def test_bootstrap_seed(self):
        x = np.arange(18).reshape(9,2)
        rng = np.random.default_rng([9100001,972])
        index = rng.integers(3,size=(20000,3,3)) + np.arange(3)[None,:,None]*3
        expected = np.percentile(x.mean(1)[index].mean((1,2)),[2.5,97.5])
        np.testing.assert_array_equal(r.reporter(9)(x)['ci95'],expected)

    def test_previous_policy_and_isolated_action(self):
        r.verify_sources()
        seeds = (170170,170280,170390)
        z = r.v.stack([r.compact(r.life(seed,0)) for seed in seeds])
        previous = r.six.compact(r.prior.life(seeds[0],0))
        for key in ('ids','cost','kind','mse','inputs'):
            np.testing.assert_array_equal(previous[key],z[key][0])
        np.testing.assert_array_equal(previous['decision'][...,0],z['decision'][0,...,4])
        np.testing.assert_array_equal(previous['decision'][...,2],z['decision'][0,...,5])
        self.assertEqual(len(r.aggregate(z)['panels']),3)
        ranker, model = r.restore(z,0)
        del model.control, model.frequency, model.sizes, model.split
        seed = int(z['seeds'][0,5])
        book = r.v.library(seed)
        rows, _ = r.v.world(seed,book,True)
        for t, (_, _, x, y, target) in enumerate(rows):
            self.assertRaises(ValueError,r.deploy,book,x,y,ranker,model,.003)
            pick, alt, graph, price = r.deploy(book,x[:48],y[:48],ranker,model,.003)
            self.assertEqual(pick,z['decision'][0,0,t,1,0])
            self.assertEqual(alt,z['candidate'][0,0,t,1])
            self.assertEqual(price,z['cost'][0,0,t,pick])
            self.assertEqual(np.mean((graph.predict(x[64:])-target)**2),z['mse'][0,0,t,pick])
