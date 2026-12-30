from itertools import combinations
from unittest import TestCase
from unittest.mock import patch
import numpy as np
import route10 as r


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

    def test_veto_strictness_and_frozen_h(self):
        self.assertEqual(r.nine.accept(2, 1, 0., .1, .5, .020, .5, .020), (1,1,1,1,1))
        self.assertEqual(r.nine.accept(2, 1, .001, .1, .5, .020, .5, .020), (2,2,2,1,1))
        self.assertEqual(r.nine.accept(2, 1, -.001, .1, .5, .021, .5, .020), (1,1,1,2,1))
        self.assertEqual(r.nine.accept(2, 1, 0., .8, .5, .004, .5, .004), (1,1,1,1,1))
        self.assertEqual(r.nine.accept(2, 2, 0., .5, .5, .1, .5, .1), (2,2,2,2,2))

    def test_benefit_is_complementary_only_in_x_and_b(self):
        self.assertEqual(r.nine.accept(0, 1, 0., .1, .4, .04, .8, .04), (1,0,0,0,1))
        self.assertEqual(r.nine.accept(0, 1, 0., .1, .6, .04, .2, .04), (0,1,1,0,0))
        self.assertEqual(r.nine.accept(0, 1, 0., .1, .6, .04, .2, .09), (1,1,1,0,0))

    def test_orientation_and_missing_direction(self):
        from types import SimpleNamespace
        m = SimpleNamespace()
        z = np.ones((3,1))
        ids = np.array([[[0,1,2],[0,2,3],[2,1,0]]]*3)
        y = np.array([[0.,.04,0.],[0.,.3,0.],[0.,0.,0.]])
        r.nine.fit_risk(m,z,ids,y)
        p = np.array([.2,.3,.4])
        np.testing.assert_allclose(r.risk(m,z,p,0,1),[.2,1.,.07,1.,.05])
        np.testing.assert_allclose(r.risk(m,z,p,1,0),[.2,0.,.05,0.,.07])
        np.testing.assert_allclose(r.risk(m,z,p,2,1),[.4,1.,.07,1.,.05])
        np.testing.assert_allclose(r.risk(m,z,p,1,2),[.4,0.,.05,0.,.07])
        self.assertEqual(m.sign_mean[1], .5)
        self.assertEqual(r.risk(m,z,p,1,1),(0.,)*5)

    def test_duplicate_lists(self):
        triplet = np.array([[0,1,2],[2,1,0],[1,0,2]])
        self.assertFalse(r.seven.distinct(triplet).any())
        self.assertEqual(r.seven.challenge(1,triplet,np.arange(3),0,np.ones(3)),(1,1))

    def test_bootstrap_seed(self):
        x = np.arange(18).reshape(9,2)
        rng = np.random.default_rng([30100001,1002])
        index = rng.integers(3,size=(20000,3,3)) + np.arange(3)[None,:,None]*3
        expected = np.percentile(x.mean(1)[index].mean((1,2)),[2.5,97.5])
        np.testing.assert_array_equal(r.reporter(9)(x)['ci95'],expected)


    def test_fresh_pairs(self):
        full = dict(joint_laws=np.array(['a+b','a','c']),pool_laws=np.array([['d+e']]),
                    laws=np.array([['b+a','e+d','a+c','a','a+b']]),kind=np.array([[1,1,1,0,2]]))
        np.testing.assert_array_equal(r.repeated(full), [[True,True,False,False,False]])

    def test_conditional_denominator(self):
        gap = np.array([[[1.,5.,9.]],[[4.,4.,4.]],[[6.,7.,8.]]])
        mask = np.array([[[1,0,0]],[[1,1,1]],[[0,1,1]]],bool)
        answer = r.contrast(gap,mask,r.reporter(3))
        self.assertEqual(answer['by_series'],[1.,4.,7.5])
        self.assertNotEqual(answer['mean'],gap[mask].mean())
        mask[0] = False
        with self.assertRaises(ValueError):
            r.contrast(gap,mask,r.reporter(3))

    def test_sequence_and_movable_events(self):
        ok = dict(ci95=[.001,.002],wins=2)
        def record():
            return dict(gains={k:ok for k in ('H','K','U','V','R','J','S','permutation')},
                        effects=dict(vetoed=30,vetoed_effective=10,movable=30,moved_effective=10))
        panel = dict(policies={k:dict(mse={label:1. for label in r.KINDS}) for k in ('Q','K','R')},
                     Q=record(),K=record(),different=30,effective=10,
                     fresh={k:ok for k in ('Q_H','K_H','Q_K')})
        a = r.comparisons(panel)
        self.assertTrue(a['passed'] and a['doubling'] and a['full']['K'])
        panel['K']['effects']['moved_effective'] = 9
        b = r.comparisons(panel)
        self.assertFalse(b['timing']['K'] or b['full']['K'] or b['sufficient']['K'])
        self.assertTrue(b['passed'] and b['doubling'])
        panel['Q']['effects']['vetoed'] = 29
        c = r.comparisons(panel)
        self.assertFalse(any(c['confirmed'].values()))
        self.assertTrue(c['local']['K_H'] and c['local']['Q_K'])

    def test_previous_policy_and_isolated_action(self):
        r.verify_sources()
        seeds = (60200001,61200001,62200001)
        z = r.v.stack([r.compact(r.life(seed,0)) for seed in seeds])
        previous = r.nine.compact(r.nine.life(seeds[0],0))
        for key in ('ids','cost','kind','mse','decision','candidate',*r.RISK):
            np.testing.assert_array_equal(previous[key],z[key][0,:4])
        for key in ('joint_weights',*r.WEIGHTS):
            np.testing.assert_array_equal(previous[key],z[key][0])
        assert z['decision'].shape==(3,6,72,3,11)
        p = r.aggregate(z)['panels'][1]
        for tag in ('Q','K'):
            gain=p[tag]['gains']
            self.assertAlmostEqual(gain['H']['mean'],gain['harm_reduction']['mean']-
                gain['missed_benefit']['mean']+gain['fee_saved_vs_H']['mean'])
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
            self.assertRaises(ValueError,r.deploy,book,x,y,ranker,model,.003,'Q')
            for tag,j in (('Q',3),('K',10)):
                pick, alt, graph, price = r.deploy(book,x[:48],y[:48],ranker,model,.003,tag)
                self.assertEqual(pick,z['decision'][0,0,t,1,j])
                self.assertEqual(alt,z['candidate'][0,0,t,1])
                self.assertEqual(price,z['cost'][0,0,t,pick])
                self.assertEqual(np.mean((graph.predict(x[64:])-target)**2),z['mse'][0,0,t,pick])
