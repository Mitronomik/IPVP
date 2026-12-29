"""Small regression and adversarial checks using only technical seeds."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from unittest.mock import patch
import depth11 as exp


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        exp.d5.prev.setup()
        cls.core,cls.nets,cls.b,_ = exp.load(50001)
        cls.learning = exp.generate(950299,0,3,cls.core,cls.nets,cls.b)
        cls.net,cls.state = exp.train(950299,cls.learning)
        cls.sample = exp.generate(950299,1,3,cls.core,cls.nets,cls.b)
        cls.sample['score'],cls.sample['simple'] = exp.decide(cls.net,cls.state,cls.sample['x'])

    def test_support(self):
        for world,valid in [('base',[0,1,3,7]),('held',[2,4,5,6])]:
            self.assertTrue(np.isin(exp.observe(100,world,100)[0][:,:4],valid).all())

    def test_mixed_draw_uses_whole_records(self):
        x = exp.observe(101,'mix',400)[0]
        held = np.isin(x[:,:4],[2,4,5,6])
        self.assertTrue((held.all(1)==held.any(1)).all())
        self.assertTrue(0<held.sum()<1600)

    def test_unique_streams(self):
        ids = [seed*1000+100*m+10*w+j for seed in exp.SEEDS for m in (0,1)
               for w in range(2+m) for j in range(4)]
        self.assertEqual(len(ids),len(set(ids)))

    def test_pairing(self):
        self.assertEqual(self.sample['future'].shape,(3,3,2))
        self.assertEqual(self.sample['probe'].shape,(3,3))
        self.assertEqual(self.sample['score'].shape,(3,3,2))

    def test_only_bought_answers_visible(self):
        hidden = exp.block(341,'base',2,64,self.core,self.nets,1.e9)
        self.assertFalse(hidden['pay'].any())
        before = exp.prefix(hidden)
        hidden['delta'][:] = 300
        hidden['cost'][:] = 400
        hidden['error_saved'][:] = 500
        np.testing.assert_array_equal(before,exp.prefix(hidden))
        np.testing.assert_array_equal(before[:,3],before[:,4])

    def test_first_choice_cannot_see_truth_or_new_measurements(self):
        x,y,k,fresh = exp.observe(341,'held',128)
        first = exp.block(341,'held',2,64,self.core,self.nets,self.b)
        with patch.object(exp,'observe',return_value=(x,1-y,k,-fresh)):
            alternate = exp.block(341,'held',2,64,self.core,self.nets,self.b)
        for key in ('score','pay'):
            np.testing.assert_array_equal(first[key],alternate[key])
        self.assertFalse(np.array_equal(first['mse'],alternate['mse']))

    def test_no_access_to_probe_or_continuation(self):
        alt = {k:v.copy() for k,v in self.sample.items()}
        for k in ('probe','future','bias','probe_score','probe_delta'):
            alt[k].fill(5)
        score,rule = exp.decide(self.net,self.state,alt['x'])
        np.testing.assert_array_equal(score,self.sample['score'])
        np.testing.assert_array_equal(rule,self.sample['simple'])

    def test_rule_uses_absolute_change(self):
        f = np.zeros((1,2,14))
        f[0,0,2] = .25
        f[0,1,9] = .25
        _,r = exp.decide(self.net,self.state,f)
        self.assertFalse(r[...,0].any())
        self.assertTrue(r[...,1].all())

    def test_grid_equal_scores_choose_zero(self):
        s = np.array([[.2,.3]])
        np.testing.assert_array_equal(exp.refit(s,1+s),[0.])

    def test_strict_threshold(self):
        s = np.array([[0.]])
        np.testing.assert_array_equal(exp.refit(s,np.ones_like(s)),[-.002])
        np.testing.assert_array_equal(exp.refit(s,-np.ones_like(s)),[0.])

    def test_global_opportunity_cost(self):
        d = self.sample
        mask = d['probe_score'].astype(float)<=self.b
        np.testing.assert_allclose((mask*d['probe_delta']).sum(-1),d['probe'],atol=1.e-12)
        np.testing.assert_allclose(mask.sum(-1)/480,d['probe_control'])

    def test_denominators(self):
        z = {'probe':np.array([128.]),'future':np.array([[128.,4096.]])}
        np.testing.assert_allclose(exp.benefits(z),1.)

    def test_always(self):
        z = dict(self.sample,score=np.ones_like(self.sample['score']))
        a = exp.effects(z)
        for key in ('vs_always','vs_permuted','vs_flip'):
            np.testing.assert_allclose(a[key],0.)

    def test_never_including_ties(self):
        z = dict(self.sample,score=np.zeros_like(self.sample['score']))
        a = exp.effects(z)
        for key in ('vs_global','probe','future','request','vs_permuted','vs_flip'):
            np.testing.assert_allclose(a[key],0.)

    def test_permutation_preserves_horizon(self):
        net = self.sample
        rewards = exp.benefits(net)[:2].reshape(-1,2)
        calls = (net['score'][:2]>0).reshape(-1,2)
        average = np.mean([np.roll(calls,i,axis=0)*rewards for i in range(len(calls))],axis=0)
        exact = exp.effects(net)['vs_permuted'][:2].reshape(-1,2)
        np.testing.assert_allclose(calls*rewards-average,exact,atol=1.e-12)

    def test_unknown_world_not_in_permutation(self):
        x = self.sample['score'].copy()
        x[2] *= -1
        a = exp.effects(self.sample)
        b = exp.effects(dict(self.sample,score=x))
        np.testing.assert_array_equal(a['vs_permuted'][:2],b['vs_permuted'][:2])

    def test_weights_frozen(self):
        self.assertTrue(all(not p.requires_grad for p in self.net.parameters()))
        self.assertEqual(sum(p.numel() for p in self.net.parameters()),138)

    def test_summary_is_finite_json(self):
        rows = [r for seed in range(13) for r in exp.summarize(seed,self.sample)]
        z = exp.combine(rows)
        json.dumps(z,allow_nan=False)
        self.assertTrue(type(z['primary']) is bool)

    def test_requires_full_sample(self):
        rows = [r for seed in range(12) for r in exp.summarize(seed,self.sample)]
        with self.assertRaises(AssertionError):
            exp.combine(rows)

    def test_no_overwrite(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name)/'sample.npz'
            exp.d10.save_npz(path,dict(test=np.array([1])),False)
            with self.assertRaises(FileExistsError):
                exp.d10.save_npz(path,dict(test=np.array([2])),False)


if __name__=='__main__':
    unittest.main()
