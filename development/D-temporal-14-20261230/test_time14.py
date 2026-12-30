import tempfile
from pathlib import Path
import unittest

import numpy as np
import torch

import time14 as t


class StimulusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        path=t.src.old.PREV/'results'/'weights_840301.npz'
        with np.load(path,allow_pickle=False) as data:
            gate=t.src.prior.restore(data,'agent')
        cls.d = t.prev.events(3601499,gate)
        cls.d['G'] = cls.d['F']+32
        cls.roles,cls.tips=t.stimuli(cls.d)
        cls.net=t.ten.network()
        with np.load(t.THIRTEEN/'results'/'line_1201301.npz',allow_pickle=False) as archive:
            cls.net.load_state_dict({k:torch.from_numpy(archive['train_'+k]) for k in cls.net.state_dict()})
        t.evaluate(cls.d,cls.net)

    def test_schedule(self):
        for addr in range(2):
            np.testing.assert_array_equal(np.sort(self.d['d'][self.d['start']==addr]),np.repeat([4,12,24],16))
        self.assertTrue((self.d['G']+48<=224).all())

    def test_restored_at_f(self):
        for k,r in enumerate(self.roles):
            use=(np.arange(224)>=self.d['F'][:,None])&(np.arange(224)<self.d['G'][:,None])
            start=np.broadcast_to(self.d['start'][:,None],r.shape)
            np.testing.assert_array_equal(r[use],start[use])
            np.testing.assert_array_equal(r[:,-1],self.d['start']^(k%2))

    def test_noise_uses_null_advice(self):
        mask=(np.arange(224)>=self.d['S'][:,None])&(np.arange(224)<self.d['F'][:,None])
        for k in (2,3):
            for w in (0,1):
                np.testing.assert_array_equal(self.tips[:,w,k][:,mask],self.tips[:,2,k][:,mask])

    def test_observation_balance(self):
        for subset in (self.d['buy'],~self.d['buy']):
            hits = subset & (self.tips==self.d['phase'])
            self.assertTrue((hits.reshape(2,3,4,6,16,224).sum(-2)==6).all())

    def test_prefix_equal_through_switch(self):
        early=np.arange(224)<=self.d['G'][:,None]
        for m in (0,2):
            for k in ('action','width'):
                x=self.d[k]
                np.testing.assert_array_equal(x[:,m][...,early],x[:,m+1][...,early])

    def test_no_current_feedback(self):
        # Change the feedback at the last step. Choices at that step cannot move.
        v={k:x.copy() for k,x in self.d.items() if k not in ('action','width')}
        for k in ('A','B'):
            v[k][..., -1]=v[k][..., -1][::-1]
        t.evaluate(v,self.net)
        for k in ('action','width'):
            np.testing.assert_array_equal(v[k],self.d[k])

    def test_own_matches_substitution(self):
        for j,k in enumerate([4,12,32]):
            idx=self.d['width']==k
            a=self.d['action']
            np.testing.assert_array_equal(a[:,:,0][idx],a[:,:,6+j][idx])

    def test_invalid_payments(self):
        v=dict(self.d,buy=self.d['buy'].copy())
        v['buy'][0,0]^=True
        with self.assertRaises(AssertionError):
            t.evaluate(v,self.net)

    def test_differing_masks(self):
        _,row=t.summarize(self.d,0)
        self.assertEqual(row['specificity'],row['resume']-row['stable'])
        self.assertEqual(row['sequence'],row['seq_net']-row['seq_shift'])

    def test_verify_archive_mutation(self):
        with tempfile.TemporaryDirectory() as folder:
            f=Path(folder)/'a.npz'
            t.ten.archive(f,{'data':np.arange(2)},False)
            with self.assertRaises(AssertionError):
                t.ten.archive(f,{'data':np.arange(2,dtype=np.float64)},True)


class ChoiceTests(unittest.TestCase):
    def setUp(self):
        self.width=np.array([[32,4],[32,12]])
        self.keep=np.array([[True,False]]*2)
        self.good=np.zeros((9,2,2),bool)
        self.good[8,:,0]=True
        self.good[6:8,:,1]=True
        self.address=self.good.astype(int)
        self.active=np.ones((2,2),bool)

    def seq(self):
        return t.paired(self.width,self.good,self.address,self.active,self.keep,~self.keep)

    def test_joint_success(self):
        x,y=self.seq()
        self.assertTrue(x.all() and y.all())

    def test_no_splicing(self):
        self.active=np.eye(2,dtype=bool)
        x,y=self.seq()
        self.assertFalse(x.any() or y.any())

    def test_both_short_must_lose(self):
        self.good[7,0,0]=True
        x,y=self.seq()
        self.assertEqual(x.tolist(),[False,True])
        self.assertTrue(y.all())

    def test_contradictory_evidence_can_be_wrong(self):
        self.good[6:8,:,1]=False
        x,y=self.seq()
        self.assertFalse(x.any())
        self.assertTrue(y.all())

    def test_permutation_matches_groups(self):
        a=np.arange(96)
        b=t.shift(a)
        np.testing.assert_array_equal(a//8,b//8)
        np.testing.assert_array_equal(t.shift(b),a)
        self.assertFalse((a==b).any())

    def test_small_p_negative_is_not_win(self):
        e=t.prev.estimate([-1]*13)
        self.assertFalse(t.prev.holm({'x':e},['x'],True)['x']['passed'])

    def test_distinct_coverage_threshold(self):
        lines=[]
        for i in range(13):
            for w in t.WORLDS:
                row=dict(seed=i,world=w,useful=29 if not i else 0,different=30 if not i else 0)
                row.update({k:1. for k in t.MAIN+t.PRACTICAL})
                for k in t.MODES:
                    row['coin_'+k]=0.
                    row['A_'+k]=.5
                lines.append(row)
        self.assertFalse(t.totals(lines)['primary'])
        lines[0]['useful']=30
        self.assertTrue(t.totals(lines)['practical'])
        for r in lines:
            if r['world']=='null':
                r['A_noise_switch']=.99
        self.assertFalse(t.totals(lines)['primary'])


if __name__=='__main__':
    unittest.main()
