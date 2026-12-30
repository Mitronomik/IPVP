from itertools import combinations
from unittest import TestCase
from unittest.mock import patch
import numpy as np
import route11 as r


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

    def test_adjusted_strict_cutoff(self):
        self.assertFalse(r.adjusted(dict(corrected=[0.,.1],wins=3)))
        self.assertFalse(r.adjusted(dict(corrected=[.001,.1],wins=1)))
        self.assertTrue(r.adjusted(dict(corrected=[.001,.1],wins=2)))

    def test_threshold(self):
        self.assertFalse(r.keep(1.,0.,0.,.00025,0.))
        self.assertTrue(r.keep(1.,0.,0.,.000251,0.))
        self.assertFalse(r.keep(1.,0.,0.,.000251,.0001))
        self.assertFalse(r.keep(0.,0.,0.,.05,0.))

    def test_direction(self):
        self.assertTrue(r.keep(.5,.4,.01,.01,0.))
        self.assertFalse(r.keep(.5,.6,.01,.01,0.))
        self.assertFalse(r.keep(.5,.4,.1,.01,0.))
        self.assertTrue(r.keep(.5,.6,.01,.1,0.))

    def test_orientation_and_missing_direction(self):
        from types import SimpleNamespace
        m = SimpleNamespace()
        z = np.ones((3,1))
        ids = np.array([[[0,1,2],[0,2,3],[2,1,0]]]*3)
        y = np.array([[0.,.04,0.],[0.,.3,0.],[0.,0.,0.]])
        r.eight.fit_risk(m,z,ids,y)
        r.seven.train_pairwise(m,10,z,ids,y)
        p = np.array([.2,.3,.4])
        np.testing.assert_allclose(r.factors(m,z,p,0,1),[.2,1.,.07,.05,2/3,1.,.07,.05])
        np.testing.assert_allclose(r.factors(m,z,p,1,0),[.2,0.,.05,.07,2/3,0.,.05,.07])
        np.testing.assert_allclose(r.factors(m,z,p,2,1),[.4,1.,.07,.05,2/3,1.,.07,.05])
        np.testing.assert_allclose(r.factors(m,z,p,1,2),[.4,0.,.05,.07,2/3,0.,.05,.07])
        self.assertEqual(m.sign_mean[1], .5)
        self.assertEqual(r.factors(m,z,p,1,1),(0.,)*8)

    def test_duplicate_lists(self):
        triplet = np.array([[0,1,2],[2,1,0],[1,0,2]])
        self.assertFalse(r.seven.distinct(triplet).any())
        self.assertEqual(r.seven.challenge(1,triplet,np.arange(3),0,np.ones(3)),(1,1))

    def test_bootstrap_seed(self):
        x = np.arange(18).reshape(9,2)
        rng = np.random.default_rng([40100001,1102])
        index = rng.integers(3,size=(20000,3,3)) + np.arange(3)[None,:,None]*3
        expected = np.percentile(x.mean(1)[index].mean((1,2)),[2.5,97.5])
        np.testing.assert_array_equal(r.reporter(9)(x)['ci95'],expected)


    def test_fresh_pairs(self):
        full = dict(joint_laws=np.array(['a+b','a','c']),pool_laws=np.array([['d+e']]),
                    laws=np.array([['b+a','e+d','a+c','a','a+b']]),kind=np.array([[1,1,1,0,2]]))
        np.testing.assert_array_equal(r.ten.repeated(full), [[True,True,False,False,False]])

    def test_conditional_denominator(self):
        gap = np.array([[[1.,5.,9.]],[[4.,4.,4.]],[[6.,7.,8.]]])
        mask = np.array([[[1,0,0]],[[1,1,1]],[[0,1,1]]],bool)
        answer = r.ten.contrast(gap,mask,r.reporter(3))
        self.assertEqual(answer['by_series'],[1.,4.,7.5])
        self.assertNotEqual(answer['mean'],gap[mask].mean())
        mask[0] = False
        with self.assertRaises(ValueError):
            r.ten.contrast(gap,mask,r.reporter(3))

    def test_adjusted_percentiles(self):
        x = np.arange(18).reshape(9,2)
        rng = np.random.default_rng([40100001,1102])
        index = rng.integers(3,size=(20000,3,3)) + np.arange(3)[None,:,None]*3
        expected = np.percentile(x.mean(1)[index].mean((1,2)),[2.5/3,100.-2.5/3])
        np.testing.assert_array_equal(r.reporter(9)(x)['corrected'],expected)

    def test_previous_policy_and_isolated_action(self):
        r.verify_sources()
        seeds = (70200001,71200001,72200001)
        z = r.v.stack([r.compact(r.life(seed,0)) for seed in seeds])
        previous = r.ten.compact(r.ten.life(seeds[0],0))
        for key in ('ids','cost','kind','mse','candidate'):
            old=previous[key][:4]
            np.testing.assert_array_equal(old[...,1] if key=='candidate' else old,z[key][0])
        for i,j in [(8,4),(9,5),(10,6),(11,7),(12,8),(13,9),(14,3),(15,10)]:
            np.testing.assert_array_equal(previous['decision'][:4,:,1,j],z['decision'][0,:,:,i])
        for key in ('joint_weights',*r.ten.WEIGHTS):
            np.testing.assert_array_equal(previous[key],z[key][0])
        self.assertEqual(z['decision'].shape,(3,4,72,16))
        stats=r.aggregate(z)
        import json
        self.assertEqual(stats,json.loads(json.dumps(stats,allow_nan=False)))
        self.assertFalse(stats['support'])
        self.assertFalse(stats['primary'])
        ranker, model = r.restore(z,0)
        seed = int(z['seeds'][0,5])
        book = r.v.library(seed)
        rows, recipe = r.v.world(seed,book,True)
        changed = []
        for kind, truth, x, y, target in rows:
            u, w = x.copy(), y.copy()
            u[48:] *= -1.
            w[48:] *= -1.
            changed.append((kind,truth,u,w,target+1.))
        with patch.object(r.v,'world',return_value=(changed,recipe)):
            altered = r.assess(seed,book,ranker,model)
        for key in ('ids','cost','decision','candidate',*r.RISK):
            np.testing.assert_array_equal(altered[key],z[key][0,0])
        self.assertTrue(np.any(altered['mse']!=z['mse'][0,0]))
        del model.sizes, model.split
        for t, (_, _, x, y, target) in enumerate(rows):
            self.assertRaises(ValueError,r.deploy,book,x,y,ranker,model)
            pick, graph, price = r.deploy(book,x[:48],y[:48],ranker,model)
            self.assertEqual(pick,z['decision'][0,0,t,0])
            self.assertEqual(price,z['cost'][0,0,t,pick])
            self.assertEqual(np.mean((graph.predict(x[64:])-target)**2),z['mse'][0,0,t,pick])
