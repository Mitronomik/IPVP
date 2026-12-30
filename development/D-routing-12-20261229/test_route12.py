from unittest import TestCase
from unittest.mock import patch
from itertools import combinations
from types import SimpleNamespace
import json
import numpy as np
import route12 as r
from audit12 import inspect


def sample():
    z = dict(kind=np.array([1,1,1,1,1,1,0,1]),
             base=np.array([0,0,0,0,1,1,1,0]),
             candidate=np.array([1,1,1,1,0,0,0,0]),
             allowed=np.array([1,0,0,1,1,1,1,0],bool),
             mse=np.array([[0,.01,0],[.1,0,0],[.1,.1,0],[0,1e-10,0],
                           [0,.4,0],[0,.4,0],[.5,0,0],[0,.5,0]]))
    return z


class Guards(TestCase):
    def test_strata(self):
        z = sample()
        got = r.domains(z)
        np.testing.assert_array_equal(got['all'],[1,1,1,1,1,1,0,0])
        np.testing.assert_array_equal(got['accepted'],[1,0,0,1,1,1,0,0])
        np.testing.assert_array_equal(got['rejected'],[0,1,1,0,0,0,0,0])

    def test_calibration(self):
        z = sample()
        tables = r.calibration(z)
        self.assertEqual(tables['accepted']['prob'][0][1],2/3)
        self.assertEqual(tables['rejected']['prob'][0][1],1/3)
        self.assertEqual(tables['all']['prob'][0][1],.5)
        self.assertEqual(tables['all']['prob'][1][0],.25)
        self.assertEqual(tables['rejected']['prob'][1][0],.5)
        self.assertEqual(tables['all']['n'][0][1],2)
        self.assertEqual(tables['accepted']['worse'][1][0],0)
        self.assertEqual(tables['all']['prob'][2][0],.5)

    def test_conditional_denominators(self):
        z = sample()
        z.update(q=np.ones(8),q0=np.zeros(8),repeated=np.zeros(8,bool))
        out = r.conditional(z,r.calibration(z),lambda gain:float(gain.mean()))
        self.assertEqual(out['accepted']['changed'],3)
        self.assertEqual(out['accepted']['n'],4)
        self.assertEqual(out['accepted']['brier']['model'],2/3)
        self.assertEqual(out['accepted']['brier']['half'],.25)
        self.assertEqual(out['accepted']['gains']['half'],(.75-2)/7)
        self.assertEqual(out['all']['negative_control'],.5)
        self.assertEqual(out['rejected']['changed'],1)

    def test_match_exact(self):
        cost = np.array([[[[2,5,6],[3,6,8],[5,8,8],[4,7,9],[1,4,6]]]])
        mse = np.array([[[[1.,3.,1.],[6.,1.,1.],[5.,4.,1.],[0.,1.,2.],[3.,1.,2.]]]])
        kind = np.array([[[1,1,1,1,2]]])
        base = np.zeros_like(kind)
        candidate = np.ones_like(kind)
        sel = np.array([[[1,0,1,0,1]]])
        fraction, best, _ = r.match(kind,cost,mse,base,candidate,sel)
        choices = []
        for pair in combinations(range(4),2):
            idx = np.array([int(i in pair) for i in range(4)]+[1]).reshape(kind.shape)
            self.assertEqual(r.take(cost,idx).sum(),r.take(cost,sel).sum())
            choices.append(r.take(mse,idx))
        np.testing.assert_array_equal(np.mean(choices,axis=0),
                                      fraction*mse[...,1]+(1-fraction)*mse[...,0])
        self.assertEqual(min(x.sum() for x in choices),r.take(mse,best.astype(int)).sum())

    def test_holm(self):
        z = {k:dict(p=p,wins=2,ci95=[.001,.03])
             for k,p in enumerate((.015,.009,.038,.010))}
        r.holm(z)
        np.testing.assert_allclose([a['holm'] for a in z.values()],[.036,.036,.038,.036])
        self.assertTrue(all(a['significant'] for a in z.values()))
        z[3]['wins'] = 1
        z[0]['ci95'][0] = 0.
        z[2]['p'] = .051
        r.holm(z)
        self.assertEqual([a['significant'] for a in z.values()],[False,True,False,False])

    def test_holm_step_down(self):
        z = {k:dict(p=p,wins=3,ci95=[.001,.03]) for k,p in enumerate((.013,.014,.015,.016))}
        r.holm(z)
        self.assertFalse(any(a['significant'] for a in z.values()))

    def test_stratified_seed(self):
        x = np.arange(18).reshape(9,2)
        draws = np.random.default_rng([50100001,1202]).integers(3,size=(20000,3,3))
        draws += np.arange(3)[None,:,None]*3
        expected = np.percentile(x.mean(1)[draws].mean((1,2)),[2.5,97.5])
        report = r.reporter(9)
        np.testing.assert_array_equal(report(x)['ci95'],expected)
        self.assertEqual(report(x)['p'],2/20001)
        self.assertEqual(report(np.zeros_like(x))['p'],1.)

    def test_strict_price_and_threshold(self):
        self.assertFalse(r.old.keep(1.,0.,0.,.00025,0.))
        self.assertTrue(r.old.keep(1.,0.,0.,.000251,0.))
        self.assertFalse(r.old.keep(1.,0.,0.,.000251,.0001))
        self.assertFalse(r.old.keep(0.,0.,0.,.05,0.))

    def test_reverse(self):
        model = SimpleNamespace()
        z = np.ones((3,1))
        ids = np.array([[[0,1,2],[0,2,3],[2,1,0]]]*3)
        y = np.array([[0.,.04,0.],[0.,.3,0.],[0.,0.,0.]])
        r.old.eight.fit_risk(model,z,ids,y)
        r.seven.train_pairwise(model,10,z,ids,y)
        p = np.array([.2,.3,.4])
        np.testing.assert_allclose(r.old.factors(model,z,p,0,1),[.2,1.,.07,.05,2/3,1.,.07,.05])
        np.testing.assert_allclose(r.old.factors(model,z,p,1,0),[.2,0.,.05,.07,2/3,0.,.05,.07])
        self.assertEqual(r.old.factors(model,z,p,1,1),(0.,)*8)

    def test_same_lists(self):
        triplet = np.array([[0,1,2],[2,1,0],[1,0,2]])
        self.assertFalse(r.seven.distinct(triplet).any())
        self.assertEqual(r.seven.challenge(1,triplet,np.arange(3),0,np.ones(3)),(1,1))

    def test_quota_only_on_rejected(self):
        ids = np.array([[0,1,2],[0,1,3],[0,1,2]])
        f = (None,None,np.zeros(3),np.ones(3),np.array([.0,.0,.0]))
        def mock(m,h,p,base,alt):
            return (1.,0.,.01,.02,1.,.1,.01,.02) if base==0 else (1.,1.,.02,.01,1.,.9,.02,.01)
        with patch.object(r.seven,'forecast',return_value=f),patch.object(r.old,'factors',mock):
            def decide(n):
                return r.plans(None,None,ids,np.ones(3),r.HALF,n)
            self.assertEqual(decide(0)['candidate'],1)
            self.assertEqual(decide(0)['decision'][-1],0)
            self.assertEqual(decide(1)['decision'][-1],1)
            self.assertEqual(decide(1)['decision'][0],0)
            f[-1][0] = .02
            self.assertTrue(decide(0)['allowed'])
            self.assertEqual(decide(0)['decision'][-1],1)
            self.assertEqual(decide(0)['decision'][0],1)

    def test_cost_sign_and_no_clipping(self):
        row = r.impact(np.array([1,0,1,1],bool),np.array([-.3,1,.2,0]),np.array([.01,2,.02,.01]))
        self.assertAlmostEqual(row['net'],.06)
        self.assertEqual(row['outcomes'],dict(better=1,worse=1,tied=1))


class Simulation(TestCase):
    @classmethod
    def setUpClass(cls):
        r.verify_sources()
        cls.seeds = (89100001,89200001,89300001)
        cls.table = np.array([[.5,.1,.2],[.4,.5,.5],[.6,.7,.5]])
        cls.z = r.v.stack([r.compact(r.life(seed,0,cls.table)) for seed in cls.seeds])

    def test_equal_to_previous(self):
        previous = r.old.compact(r.old.life(self.seeds[0],0))
        for key in ('ids','cost','kind','mse','candidate','joint_weights',*r.WEIGHTS):
            np.testing.assert_array_equal(previous[key],self.z[key][0])
        for i,j in [(0,0),(2,3),(8,4),(9,5),(11,6),(12,7),(13,8)]:
            np.testing.assert_array_equal(previous['decision'][...,i],self.z['decision'][0,...,j])
        mask = self.z['allowed'][0]
        for name in r.RISK:
            np.testing.assert_array_equal(previous[name][mask],self.z[name][0][mask])

    def test_held_out_input(self):
        z = self.z
        ranker,model = r.old.restore(z,0)
        seed = int(z['seeds'][0,5])
        book = r.v.library(seed)
        rows,recipe = r.v.world(seed,book,True)
        changed = []
        for kind,truth,x,y,target in rows:
            u,w = x.copy(),y.copy()
            u[48:] *= -1.
            w[48:] *= -1.
            changed.append((kind,truth,u,w,target+1.))
        with patch.object(r.v,'world',return_value=(changed,recipe)):
            altered = r.assess(seed,book,ranker,model,self.table)
        for key in ('ids','cost','decision','candidate','base','allowed','qcal',*r.RISK):
            np.testing.assert_array_equal(altered[key],z[key][0,0])
        self.assertTrue(np.any(altered['mse']!=z['mse'][0,0]))
        self.assertRaises(ValueError,r.deploy,book,x,y,ranker,model,self.table,3)

    def test_mutated_decision(self):
        z = self.z.copy()
        z['decision'] = z['decision'].copy()
        z['decision'][0,0,0,0] = (1+z['decision'][0,0,0,0])%3
        with self.assertRaises(AssertionError):
            r.validate(z,self.table)

    def test_independent_scorer(self):
        row,counts = inspect(self.z,0,set(),self.table)
        self.assertEqual(len(row),28)
        np.testing.assert_array_equal(counts[0],counts[1]+counts[2])

    def test_low_support(self):
        cal = r.calibration(self.z)
        cal['accepted']['prob'] = self.table.tolist()
        res = r.aggregate(self.z,cal)
        self.assertEqual(res,json.loads(json.dumps(res,allow_nan=False)))
        self.assertFalse(res['coverage']['accepted'])
        self.assertFalse(res['primary'])
