from itertools import combinations
from unittest import TestCase
import numpy as np
import route9 as r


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
        self.assertEqual(r.accept(2, 1, 0., .1, .5, .020, .5, .020), (1,1,1,1,1))
        self.assertEqual(r.accept(2, 1, .001, .1, .5, .020, .5, .020), (2,2,2,1,1))
        self.assertEqual(r.accept(2, 1, -.001, .1, .5, .021, .5, .020), (1,1,1,2,1))
        self.assertEqual(r.accept(2, 1, 0., .8, .5, .004, .5, .004), (1,1,1,1,1))
        self.assertEqual(r.accept(2, 2, 0., .5, .5, .1, .5, .1), (2,2,2,2,2))

    def test_benefit_is_complementary_only_in_x_and_b(self):
        self.assertEqual(r.accept(0, 1, 0., .1, .4, .04, .8, .04), (1,0,0,0,1))
        self.assertEqual(r.accept(0, 1, 0., .1, .6, .04, .2, .04), (0,1,1,0,0))
        self.assertEqual(r.accept(0, 1, 0., .1, .6, .04, .2, .09), (1,1,1,0,0))

    def test_orientation_and_missing_direction(self):
        from types import SimpleNamespace
        m = SimpleNamespace()
        z = np.ones((3,1))
        ids = np.array([[[0,1,2],[0,2,3],[2,1,0]]]*3)
        y = np.array([[0.,.04,0.],[0.,.3,0.],[0.,0.,0.]])
        r.fit_risk(m,z,ids,y)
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

    def test_gains_use_fixed_denominator(self):
        z = dict(kind=np.ones((3,1,4),int),decision=np.zeros((3,1,4,3,11),int),
                 candidate=np.ones((3,1,4,3),int),mse=np.zeros((3,1,4,3)))
        z['decision'][:,0,:3,1,4]=1
        z['mse'][:,0,0,1]=.3
        z['mse'][:,0,1,0]=.6
        z['mse'][:,0,3,0]=.5  # outside H
        for key,v in zip(r.RISK,(.3,.8,.03,.5,.1)):
            z[key]=np.full((3,1,4),v)
        scores = r.scores(z,r.reporter(3))
        self.assertEqual(scores['outcomes'],dict(better=3,worse=3,tied=3))
        for key,truth,a,b in [('benefit',[0,.1,0],.006,.015),
                              ('net',[-.1,.1,0],.006-.0072,.015-.0045)]:
            self.assertEqual(scores[key]['n'],9)
            improvement = sum((x-b)**2-(x-a)**2 for x in truth)
            self.assertAlmostEqual(scores[key]['gain']['mean'],improvement/4)
            self.assertAlmostEqual(scores[key]['observed'],sum(truth)/3)

    def test_bootstrap_seed(self):
        x = np.arange(18).reshape(9,2)
        rng = np.random.default_rng([20100001,992])
        index = rng.integers(3,size=(20000,3,3)) + np.arange(3)[None,:,None]*3
        expected = np.percentile(x.mean(1)[index].mean((1,2)),[2.5,97.5])
        np.testing.assert_array_equal(r.reporter(9)(x)['ci95'],expected)

    def test_previous_policy_and_isolated_action(self):
        r.verify_sources()
        seeds = (50100001,51100001,52100001)
        z = r.v.stack([r.compact(r.life(seed,0)) for seed in seeds])
        previous = r.eight.compact(r.eight.life(seeds[0],0))
        for key in ('ids','cost','kind','mse','inputs'):
            np.testing.assert_array_equal(previous[key],z[key][0])
        for old,new in zip((2,4,5,6,7,8,9),(3,4,5,6,7,8,9)):
            np.testing.assert_array_equal(previous['decision'][...,old],z['decision'][0,...,new])
        for key in ('p','q','q0','d0'):
            np.testing.assert_array_equal(previous[key],z[key][0])
        np.testing.assert_array_equal(previous['candidate'],z['candidate'][0])
        self.assertEqual(len(r.aggregate(z)['panels']),3)
        ranker, model = r.restore(z,0)
        del model.sizes, model.split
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
