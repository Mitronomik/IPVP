"""Technical checks use seeds distinct from every registered block."""
import json
import unittest
import numpy as np
import torch

import time11 as exp


class Matched(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        gate,cls.net,cls.entry = exp.inputs(0)
        cls.d = exp.nine.worlds(919901,gate)
        exp.evaluate(cls.d,cls.net)

    def test_seed_disjoint(self):
        draws = {s+j for s in exp.SEEDS for j in exp.OFFSETS}
        self.assertEqual(len(draws),26)
        self.assertTrue(draws.isdisjoint([919901,939901,919902,939902]))
        self.assertTrue(draws.isdisjoint(exp.ten.SEEDS))
        self.assertTrue(draws.isdisjoint(s+100000 for s in exp.ten.SEEDS))

    def test_frozen(self):
        self.assertFalse(self.net.training)
        self.assertTrue(all(not v.requires_grad for v in self.net.parameters()))
        self.assertEqual(self.entry['net_seed'],901001)
        self.assertEqual(self.entry['gate_seed'],840301)

    def test_pairing(self):
        d = self.d
        same = np.arange(192)<=d['S'][:,None]
        for k in ('action','width'):
            np.testing.assert_array_equal(d[k][:,0][...,same],d[k][:,1][...,same])
        for k in (4,5):
            np.testing.assert_array_equal(d['action'][:,0,0],d['action'][:,0,k])

    def test_alignment(self):
        masks = exp.windows(self.d)
        self.assertEqual(masks['delay'].sum(),12*64)
        self.assertEqual((masks['post']&self.d['buy']).sum(),76*32)
        for key,(a,b) in exp.WINDOWS.items():
            for i,t in enumerate(self.d['S']):
                np.testing.assert_array_equal(np.flatnonzero(masks[key][i]),t+np.arange(a,b))

    def test_blind_at_step(self):
        changes = {k:v.copy() for k,v in self.d.items()}
        for name in ('A','B','phase'):
            changes[name][...,100:] = (changes[name][...,100:]+1)%4
        changes['confidence'][:,100:] = 1-changes['confidence'][:,100:]
        exp.evaluate(changes,self.net)
        for name in ('action','width'):
            np.testing.assert_array_equal(changes[name][...,:101],self.d[name][...,:101])

    def test_no_unpaid_evidence(self):
        changes = {k:v.copy() for k,v in self.d.items()}
        for name in ('A','B','phase'):
            changes[name][...,~self.d['buy']] = (changes[name][...,~self.d['buy']]+1)%4
        exp.evaluate(changes,self.net)
        for name in ('action','width'):
            np.testing.assert_array_equal(changes[name],self.d[name])

    def test_donor_substitution(self):
        z = np.random.default_rng(907).choice([-3,-1,1,3],size=(5,48,32)).astype('int8')
        tie = np.arange(8)%2
        picks,widths = exp.select(self.net,z,tie)
        for j in range(48):
            w,m,r = np.unravel_index(j,(3,2,8))
            length = widths[w,0,r]
            for i,p in [(4,4),(0,5)]:
                q = z[i,j,-int(length):].sum()
                self.assertEqual(picks[p,w,m,r],int(q<0) if q else tie[r])

    def test_unchanged_ties(self):
        tie = np.arange(8)%2
        picks,_ = exp.select(self.net,np.zeros((5,48,32),dtype=np.int8),tie)
        np.testing.assert_array_equal(picks,np.broadcast_to(tie,picks.shape))

    def test_no_change_baseline(self):
        d = self.d
        r = exp.summarize(d)
        for item in r.values():
            self.assertEqual(item['D_before'],0.)
            self.assertEqual(item['vs_one_before'],0.)
            self.assertEqual(item['vs_paired_before'],0.)

    def test_statistics_json(self):
        records = exp.summarize(self.d)
        x = exp.aggregate([records,records])
        rows = [dict(seed=s,world=w,**x[w]) for s in exp.SEEDS for w in exp.WORLDS]
        out = exp.combine(rows)
        self.assertEqual(json.loads(json.dumps(out,allow_nan=False)),out)
        self.assertEqual(out['primary'],out['worlds']['strong']['checks']['primary'])
        self.assertEqual(out['benefit'],out['primary'] and out['worlds']['strong']['checks']['quality'])

    def test_tost(self):
        self.assertFalse(exp.equivalent(exp.estimate([1.]*13)))
        self.assertFalse(exp.equivalent(exp.estimate([-1.]*13)))
        self.assertFalse(exp.equivalent(exp.estimate([-5.,5.]*6+[0.])))
        self.assertTrue(exp.equivalent(exp.estimate([.9]*13)))
        self.assertTrue(exp.equivalent(exp.estimate([0.]*13)))

    def test_negative_control_blocks(self):
        rows = []
        for s in exp.SEEDS:
            for world in exp.WORLDS:
                effect = 2. if world!='null' else 0.
                d = dict(seed=s,world=world,D_delay=effect,D_late=0.,rise=effect,fall=effect,
                         gain_stable=0.,gain_single=0.,A_stable=.5,A_single=.5)
                for k in ('paired_delay','one_delay','paired_post','w4_all','w12_all','w32_all'):
                    d['vs_'+k] = .01
                rows.append(d)
        result = exp.combine(rows)
        self.assertTrue(result['primary'] and result['benefit'] and result['practical'])
        for row in rows:
            if row['world']=='null':
                row['D_delay'] = 1.
        result = exp.combine(rows)
        self.assertFalse(result['primary'] or result['benefit'] or result['practical'])


if __name__=='__main__':
    unittest.main()
