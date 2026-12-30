"""D-temporal-13 unit checks. All data use off-panel streams."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

import time13 as t

eq = np.testing.assert_array_equal


class Worlds(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        gate,_net,_meta = t.prev.prev.inputs(0)
        cls.d = t.prev.events(1499707,gate)
        torch.manual_seed(2499707)
        cls.net = t.ten.network().eval().requires_grad_(False)
        t.evaluate(cls.d,cls.net)
        cls.role,cls.tips = t.sources(cls.d)
        cls.rows = t.summarize(cls.d)

    def test_seed_ranges(self):
        sets = [set(x+i for x in t.SEEDS) for i in [0,100000,*t.OFFSETS]]
        self.assertEqual(len(set.union(*sets)),52)
        self.assertFalse(set.union(*sets)&{1499707,2499707})

    def test_common_prefix_and_address_restoration(self):
        d = self.d
        r = np.arange(96)
        eq(self.role[:,r,d['S']-1],np.tile(d['start'],(3,1)))
        eq(self.role[:,r,d['S']],np.tile(1-d['start'],(3,1)))
        eq(self.role[0,r,d['F']],1-d['start'])
        eq(self.role[1,r,d['F']],d['start'])
        eq(self.role[0],self.role[2])
        for z in d['action'],d['width']:
            pre = np.arange(224)<=d['F'][:,None]
            for i in (1,2):
                eq(z[:,0][...,pre],z[:,i][...,pre])

    def test_noise_and_null(self):
        lag = np.arange(224)-self.d['F'][:,None]
        test = (lag>=0)&(lag<16)
        for i in (0,1,2):
            eq(self.tips[:,i,2][:,test],self.tips[:,2,0][:,test])
            eq(self.tips[:,i,2][:,~test],self.tips[:,i,0][:,~test])
        for k in ('action','width'):
            eq(self.d[k][2,0],self.d[k][2,2])

    def test_future_changes_cannot_affect_current_selection(self):
        altered = self.d.copy()
        for k in ('A','B','L','phase','confidence','coin'):
            altered[k] = self.d[k].copy()
        altered['A'][...,129:],altered['B'][...,129:] = self.d['B'][...,129:],self.d['A'][...,129:]
        altered['coin'][...,130:] ^= 1
        altered['confidence'][...,129:] = 1.-altered['confidence'][...,129:]
        t.evaluate(altered,self.net)
        for k in ('action','width'):
            eq(self.d[k][...,:130],altered[k][...,:130])

    def test_unpaid_tips_are_not_used(self):
        d = self.d
        other = np.where(d['buy'],d['A'],d['B'])
        alt = dict(d,A=other,B=np.where(d['buy'],d['B'],d['A']))
        t.evaluate(alt,self.net)
        for k in ('action','width'):
            eq(d[k],alt[k])
        self.assertEqual(t.summarize(alt),self.rows)

    def test_bad_quota_rejected(self):
        tips = self.tips.copy()
        tips[0,0,0,:,3] = self.d['phase'][:,3]
        with self.assertRaises(AssertionError):
            t.balance(self.d,tips)

    def test_payments_and_perfect_self_swap(self):
        for i in range(3):
            eq(self.d['action'][:,i,0],self.d['action'][:,i,6+i])
        for row in self.rows:
            self.assertEqual(row['post_steps'],96*76)
            self.assertEqual(row['post_paid'],96*38)
            self.assertEqual(row['after_steps'],96*60)
            self.assertEqual(row['during_steps'],96*16)

    def test_signed_counts_and_partitions(self):
        for r in self.rows:
            for p in t.DONORS:
                for k in ('fixed','spoiled','length_changed','address_changed'):
                    col='_'+p+'_'+k
                    self.assertEqual(r['post'+col],r['after'+col]+r['during'+col])
                for part in ('post','during','after'):
                    gain = r[part+'_net']-r[part+'_'+p]
                    count = r[part+'_'+p+'_fixed']-r[part+'_'+p+'_spoiled']
                    self.assertAlmostEqual(gain,count/r[part+'_steps'])
                    self.assertLessEqual(r[part+'_'+p+'_address_changed'],r[part+'_'+p+'_length_changed'])

    def test_width_one_step_applied_to_recipient(self):
        rng = np.random.default_rng(3499707)
        history = rng.choice([-3,-1,1,3],size=(6,72,32)).astype(np.int8)
        ties = rng.integers(2,size=8)
        forced = torch.eye(3).repeat_interleave(8,dim=0).repeat(3,1)
        with patch.object(t.ten,'symmetric',return_value=forced):
            acts,width = t.step(self.net,history,ties)
        eq(width,np.broadcast_to(np.array([4,12,32])[None,:,None],(3,3,8)))
        for p,k in enumerate([4,12,32]):
            vals = history[0,:,-k:].sum(-1).reshape(3,3,8)
            eq(acts[6+p],np.where(vals==0,ties,vals<0))

    def test_permutation_within_group(self):
        history = np.zeros((6,144,32),np.int8)
        history[:,:,:-4] = -3
        history[:,:,-4:] = 1
        forced = torch.zeros(144,3)
        forced[4:8,0] = 1
        forced[:,1] = .5
        with patch.object(t.ten,'symmetric',return_value=forced):
            acts,_ = t.step(self.net,history,np.zeros(16,dtype=int))
        eq(acts[5,0,0],[0]*4+[1]*12)

    def test_ties_first_width(self):
        b = np.zeros((6,72,32),np.int8)
        toss = np.arange(8)%2
        with patch.object(t.ten,'symmetric',return_value=torch.zeros(72,3)):
            a,w = t.step(self.net,b,toss)
        eq(a,np.broadcast_to(toss,a.shape))
        self.assertTrue((w==4).all())


class Decisions(unittest.TestCase):
    def make_rows(self):
        return [dict(seed=i,world=w,stay_return_F=0.,
                     **{k:.01 for k in t.MAIN+t.PRACTICAL},
                     **{'A_'+m:.5 for m in t.MODES},**{'coin_'+m:0. for m in t.MODES})
                for w in t.WORLDS for i in range(13)]

    def test_control_failure_blocks_everything(self):
        rows = self.make_rows()
        assert t.summarize_lines(rows)['practical']
        for r in rows:
            if r['world']=='null':
                r['coin_noise'] = .0031
        out = t.summarize_lines(rows)
        self.assertFalse(any(out[k] for k in ('primary','practical','transfer','null_ok')))

    def test_failure_on_noise_not_masked_by_average(self):
        rows = self.make_rows()
        for r in rows:
            if r['world']=='strong':
                r['stay_vs_from_noise'] = 0.
        out = t.summarize_lines(rows)
        self.assertTrue(out['transfer'])
        self.assertFalse(out['primary'] or out['practical'])

    def test_long_condition_is_mandatory(self):
        rows = self.make_rows()
        for r in rows:
            r['return_vs_w32'] = -.002
        out = t.summarize_lines(rows)
        self.assertTrue(out['primary'])
        self.assertFalse(out['practical'])

    def test_holm_stepdown_direction_and_target(self):
        stats = {k:dict(p=p,low=lo) for k,p,lo in [('x',.01,.1),('y',.011,-.1),('z',.06,.1)]}
        r = t.prev.holm(stats,stats,True)
        self.assertEqual([x['p_holm'] for x in r.values()],[.03,.03,.06])
        self.assertEqual([x['passed'] for x in r.values()],[True,False,False])
        rows = self.make_rows()
        for row in rows:
            row['return_vs_from_stay'] = .0029
        out = t.summarize_lines(rows)
        self.assertTrue(out['primary'])
        self.assertFalse(out['meaningful'])


if __name__=='__main__':
    unittest.main()
