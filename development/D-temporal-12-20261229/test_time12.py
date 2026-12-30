"""Generator, interventions and decision rules on non-scientific seeds."""
import unittest
import numpy as np
import torch

import time12 as run


class ForkTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        gate,cls.net,cls.entry = run.prev.inputs(0)
        cls.d = run.events(949901,gate)
        run.evaluate(cls.d,cls.net)

    def test_seed_separation(self):
        main = {s+j for s in run.SEEDS for j in run.prev.OFFSETS}
        previous = {s+j for s in run.prev.SEEDS for j in run.prev.OFFSETS}
        self.assertEqual(len(main),26)
        self.assertTrue(main.isdisjoint([949901,969901,949902,969902]))
        self.assertTrue(main.isdisjoint(previous))
        self.assertTrue(main.isdisjoint(run.ten.SEEDS))
        self.assertTrue(main.isdisjoint(s+100000 for s in run.ten.SEEDS))
        self.assertEqual(run.old.T,192)

    def test_frozen(self):
        self.assertFalse(self.net.training)
        self.assertTrue(all(not v.requires_grad for v in self.net.parameters()))
        self.assertEqual(self.entry['net_seed'],901001)
        self.assertEqual(self.entry['gate_seed'],840301)

    def test_roles_and_noise(self):
        role,a,b = run.controls(self.d)
        t = np.arange(224)
        s,f = self.d['S'][:,None],self.d['F'][:,None]
        np.testing.assert_array_equal(role[0]!=role[1],t>=s)
        np.testing.assert_array_equal(role[1]!=role[2],t>=f)
        np.testing.assert_array_equal(role[3],role[0])
        during = (t>=s)&(t<f)
        for dat,key in ((a,'A'),(b,'B')):
            for w in range(3):
                np.testing.assert_array_equal(dat[w,3,during],self.d[key][2,during])
                np.testing.assert_array_equal(dat[w,3,~during],self.d[key][w,~during])

    def test_balance(self):
        for addr in range(2):
            for d in run.DURATIONS:
                match = (self.d['start']==addr)&(self.d['d']==d)
                self.assertEqual(match.sum(),16)
                self.assertTrue(np.all(self.d['buy'][match].sum(0)==8))
        self.assertTrue((self.d['F']+76<=224).all())

    def test_first_feedback_not_just_any_disagreement(self):
        paid = np.ones((1,run.T),bool)
        paid[0,0] = False
        d = dict(buy=paid,F=np.array([1]),phase=np.zeros_like(paid,int),
                 A=np.ones((1,1,run.T),int),B=np.zeros((1,1,run.T),int))
        d['B'][...,1:3]=2
        self.assertEqual(int(run.fork_time(d)[0,0]),3)
        d['B'][:]=2
        self.assertEqual(int(run.fork_time(d)[0,0]),run.T)

    def test_same_prefix(self):
        d = self.d
        same = np.arange(224)<=run.fork_time(d)[:,:,None]
        for x in (d['width'],d['action'][:,:,0]):
            np.testing.assert_array_equal(x[:,1][same],x[:,2][same])
        for m in (0,3):
            for k in (6,7):
                np.testing.assert_array_equal(d['action'][:,m,0],d['action'][:,m,k])

    def test_future_and_current_invisible(self):
        d = {k:v.copy() for k,v in self.d.items()}
        d['A'][...,106:] = (d['A'][...,106:]+2)%4
        d['B'][...,106:] = (d['B'][...,106:]+1)%4
        d['confidence'][:,106:] = 1-d['confidence'][:,106:]
        run.evaluate(d,self.net)
        for k in ('action','width'):
            np.testing.assert_array_equal(d[k][...,:107],self.d[k][...,:107])

    def test_unpaid_invisible(self):
        d = {k:v.copy() for k,v in self.d.items()}
        for name in ('A','B'):
            d[name][...,~d['buy']] = d['phase'][~d['buy']]
        run.evaluate(d,self.net)
        for k in ('action','width'):
            np.testing.assert_array_equal(d[k],self.d[k])

    def test_rule_strict_sign(self):
        h = np.ones((5,32),int)
        h[1:,:20] = -1
        h[2,-4:] = 0
        h[3,-4:] = -1
        h[4,:20] = 0
        np.testing.assert_array_equal(run.rule(h),[32,4,32,32,32])
        np.testing.assert_array_equal(run.rule(-h),run.rule(h))

    def test_one_paired_and_shift(self):
        h = np.random.default_rng(42).choice([-3,-1,1,3],size=(7,192,32)).astype('int8')
        tie = np.arange(16)%2
        a,width = run.step(self.net,h,tie)
        for i in range(192):
            w,m,r = np.unravel_index(i,(3,4,16))
            donor = width[w,[0,2,1,3][m],r]
            moved = width[w,m,r^4]
            for k,p,n in [(0,7,donor),(6,6,donor),(5,5,moved)]:
                s = h[k,i,-int(n):].sum()
                self.assertEqual(a[p,w,m,r],int(s<0) if s else tie[r])

    def test_ties(self):
        tie = np.arange(8)%2
        picks,_ = run.step(self.net,np.zeros((7,96,32),np.int8),tie)
        np.testing.assert_array_equal(picks,np.broadcast_to(tie,picks.shape))

    def test_row_balance(self):
        rows = run.summarize(self.d)
        self.assertEqual(len(rows),12)
        for row in rows:
            self.assertEqual(row['steps'],76*96)
            self.assertEqual(row['payments'],76*48)
            self.assertAlmostEqual(row['post_net']-row['post_one'],
                                   (row['fixed']-row['spoiled'])/row['steps'])
            for k in ('width','address'):
                self.assertEqual(row[k+'_responded']+row[k+'_missed_after_info']+row['no_info'],96)
            if row['mode'] in ('stable','noise'):
                self.assertEqual(row['post_net'],row['post_paired'])
                self.assertEqual(row['post_net'],row['post_one'])

    def test_holm_monotone(self):
        keys = ['a','b','c']
        x = {k:dict(p=p,low=.01) for k,p in zip(keys,[.02,.04,.021])}
        v = run.holm(x,keys,True)
        self.assertEqual([i['p_holm'] for i in v.values()],[.06]*3)
        self.assertTrue(all(not i['passed'] for i in v.values()))
        x['a']['p'] = .001
        v = run.holm(x,keys,True)
        self.assertTrue(all(i['passed'] for i in v.values()))
        self.assertFalse(any(i['passed'] for i in run.holm(x,keys,False).values()))

    def test_control_blocks(self):
        rows = []
        for seed in run.SEEDS:
            for w in run.WORLDS:
                r = dict(seed=seed,world=w,stable_stay_S=0.,stable_return_S=0.,stay_return_F=0.,
                         stay_vs_one=.004,return_vs_one=.005)
                for m in run.MODES:
                    r['A_'+m],r['coin_'+m] = .5,0.
                for p in run.POLICIES[1:6]:
                    r['both_vs_'+p] = .002
                rows.append(r)
        s = run.summarize_lines(rows)
        self.assertTrue(s['primary'] and s['transfer'] and s['practical'] and s['meaningful'])
        for r in rows:
            if r['world']=='null':
                r['stay_return_F'] = 1.
        s = run.summarize_lines(rows)
        self.assertFalse(s['primary'] or s['transfer'] or s['practical'] or s['meaningful'])


if __name__ == '__main__':
    unittest.main()
