"""Small deterministic tests. No confirmatory seed or future draws."""
from itertools import permutations
import unittest
import numpy as np
from scipy import stats
import depth12 as d


class DepthTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(952088)

    def test_strict_purchase(self):
        score = np.array([[.002,.004,.005]])
        got = d.free(score,np.array([[-10.,-.01,1.]]),.002)
        self.assertEqual(got[0],.004)

    def test_basis_wins_tie(self):
        self.assertEqual(d.free(np.array([[.1,.2]]),np.zeros((1,2)),-.02)[0],-.02)

    def test_threshold_never_decreases(self):
        score = self.rng.normal(size=(16,64))*.03
        for b in (-.1,-.002,0,.098,.1):
            self.assertTrue((d.free(score,self.rng.normal(size=score.shape),b)>=b).all())

    def test_unavailable_outcomes(self):
        c = d.old.load(50001)[:3]
        a = d.old.block(952004001,'held',5,64,*c)
        b = d.old.block(952004002,'base',5,64,*c)
        x,f = d.visible_input(d.visible(a),d.visible(b),c[-1])
        for z in (a,b):
            self.assertTrue((~z['pay']).any())
            for k in ('delta','cost','error_saved'):
                z[k][~z['pay']] = self.rng.normal(size=(~z['pay']).sum())*1e8
        u,g = d.visible_input(d.visible(a),d.visible(b),c[-1])
        np.testing.assert_array_equal(x,u)
        np.testing.assert_array_equal(f,g)

    def test_no_hidden_payoffs(self):
        score = np.full((2,6),-.01)
        np.testing.assert_array_equal(d.free(score,np.full_like(score,np.nan),0),[0,0])

    def test_free_only_observed_grid(self):
        rng = self.rng
        score = rng.uniform(-.1,.1,(11,64))
        delta = rng.normal(size=score.shape)
        bias = -.03
        result = d.free(score,delta,bias)
        for i in range(len(score)):
            def value(b):
                return sum(y for x,y in zip(score[i],delta[i]) if x>b)
            self.assertEqual(result[i],max(sorted(v for v in d.old.GRID if v>=bias),key=value))

    def test_decision_tie_prefers_history(self):
        main,off = d.choose(np.array([[0,1],[0,1]]))
        np.testing.assert_array_equal(main,[0,1])
        np.testing.assert_array_equal(main,off)

    def test_strict_positive_increment(self):
        main,off = d.choose(np.array([[-1.,2.],[.001,1.]]))
        np.testing.assert_array_equal(main,[2,1])
        np.testing.assert_array_equal(off,[0,1])

    def test_no_distinct_free(self):
        v = d.values(np.array([[8.,2.,3.,1.,-2.,1.]]),np.array([True]))
        np.testing.assert_array_equal(v[0],[[0.,0.],[-1.,2.]])
        np.testing.assert_array_equal(d.choose(v)[0],[[0,2]])

    def test_paid_budget(self):
        # Even choosing the same final threshold costs the 128 probes.
        histories = dict(score=np.full((2,128),-1.),e0=np.zeros((2,128)),
                         error_saved=np.zeros((2,128)),cost=np.full((2,128),.16))
        c = d.costs(histories,np.zeros((2,3)),True)
        np.testing.assert_allclose(c[:,2,1],.16*128)
        np.testing.assert_allclose(c[:,2,2],d.FEE*128)
        np.testing.assert_array_equal(c[:,:2,:],0)

    def test_target_shapes(self):
        z = np.zeros((2,2,3,3,3,4))
        z[:,:,0,0,:,0] = 9.
        z[:,:,:,1,:,1] = 2.
        z[:,:,:,2,:,2] = 1.
        v = d.targets(z)
        self.assertEqual(v.shape,(2,2,2,3))
        np.testing.assert_array_equal(v[:,:,0,:],1.)
        np.testing.assert_array_equal(v[:,:,1,:],2.)

    def synthetic(self):
        costs = self.rng.uniform(0,20,(1,4,3,3,3,4))
        policy = np.zeros((1,4,2,6),'int8')
        policy[0,:,:,1] = np.arange(4).reshape(-1,1)%2
        policy[0,:,:,0] = policy[0,:,:,1]
        policy[0,1:3,:,0] = 2
        return dict(totals=costs,decision=policy)

    def test_exact_permutation(self):
        z = self.synthetic()
        costs,choices = z['totals'],z['decision']
        gain = d.effects(z)['permuted'][0].mean(0)
        for i,n in enumerate((256,4224)):
            def payoff(mask):
                selection = np.where(mask,2,choices[0,:,i,1])
                sums = np.stack([costs[0,j,:,k] for j,k in enumerate(selection)])
                return -(sums[:,:,0,:3]+sums[:,:,1+i,:3]).sum(2).mean()/n
            p = choices[0,:,i,0]==2
            expect = np.mean([payoff(m) for m in permutations(p)])
            self.assertAlmostEqual(gain[i],payoff(p)-expect)

    def test_zero_effect_null(self):
        z = self.synthetic()
        z['totals'][...] = z['totals'][:,:,:,0:1]
        s = d.effects(z)
        for f in ('off','permuted','G','F','P','old','simple','cold','joint','harm','missed'):
            np.testing.assert_array_equal(s[f],0.)

    def test_invariant_groups(self):
        z = self.synthetic()
        z['decision'][... ,0] = 2
        v = d.effects(z)
        np.testing.assert_array_equal(v['movable'],False)
        np.testing.assert_array_equal(v['permuted'],0.)

    def test_hold_spend_response(self):
        v = d.effects(self.synthetic())
        np.testing.assert_allclose(v['half_price']-v['off'],.5*(v['off']-v['double_price']))

    def test_support(self):
        training = dict(profile=np.array([[[1,2,3,2],[0,1,1,0]]]))
        exam = dict(profile=np.array([[[1,2,3,2],[1,1,1,0]]]))
        np.testing.assert_array_equal(d.coverage(exam,training),[[False,True]])

    def test_holm(self):
        x = d.holm(dict(a=dict(p=.04,low=1),b=dict(p=.02,low=-3),c=dict(p=.01,low=.01)))
        self.assertEqual(x['a']['adj'],.04)
        self.assertEqual(x['c']['adj'],.03)
        self.assertFalse(x['b']['passed'])
        self.assertTrue(x['a']['passed'])

    def test_holm_monotone(self):
        x = d.holm(dict(a=dict(p=.02,low=1),b=dict(p=.021,low=1),c=dict(p=.022,low=.01)))
        for v in x.values():
            self.assertEqual(v['adj'],.06)
            self.assertFalse(v['passed'])

    def test_pair_interval(self):
        v = self.rng.normal(size=13)
        self.assertAlmostEqual(d.ci(v)['p'],stats.ttest_1samp(v,0).pvalue)
        self.assertEqual(d.ci(np.zeros(13))['p'],1.)
        self.assertEqual(d.ci(np.ones(13))['p'],0.)


if __name__=='__main__':
    unittest.main()
