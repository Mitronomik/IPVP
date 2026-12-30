import unittest

import numpy as np
import torch

import time8 as m


class Cases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(889901)
        with np.load(m.old.PREV/'results'/'weights_840301.npz',allow_pickle=False) as z:
            gate = m.prior.restore(z,'agent')
        cls.data = m.worlds(889901,gate,300,32)
        cls.net = m.network().eval()

    def test_exact_balance(self):
        d = self.data
        for mask in (d['buy'],~d['buy']):
            for world in (0,1):
                z = []
                for key in ('A','B'):
                    tip = d[key][world]
                    assert not ((tip==d['L']) & (d['phase']!=d['L'])).any()
                    bits = (tip==d['L'])+2*(tip==d['phase'])
                    z.append([((bits==k)&mask).reshape(2,16,-1).sum(1) for k in range(4)])
                    assert (z[-1][2]+z[-1][3]==6).all()
                np.testing.assert_array_equal(*z)

    def test_low_priority(self):
        d = self.data
        for paid in (d['buy'],~d['buy']):
            mask = paid & (d['confidence']<.75)
            a,b = [((d[k][0]==d['phase'])&mask).reshape(2,16,-1).sum(1) for k in ('A','B')]
            assert (a>=b).all() and (a>b).any()

    def test_blind_ablation(self):
        x,y = m.sample(self.data,False)
        b,z = m.sample(self.data,True)
        np.testing.assert_array_equal(y,z)
        full = x.reshape(-1,6,8)
        blind = b.reshape(-1,6,8)
        self.assertTrue((blind[:,:,4:]==0).all())
        np.testing.assert_allclose(full[:,:,:4]+full[:,:,4:],blind[:,:,:4],atol=1.e-6)
        assert np.any(full[:,:,4:])

    def test_threshold(self):
        d = dict(buy=np.array([0,1,1],bool), confidence=np.array([0,.75,.74]),
                 L=np.array([1,1,1]))
        np.testing.assert_array_equal(m.answers(d,np.array([2,2,2])),[1,1,2])

    def test_no_current_data(self):
        d = self.data
        changed = {k:v.copy() for k,v in d.items()}
        for k in ('confidence','L','phase','A','B','history'):
            if k=='history':
                changed[k][:,20:,:] = 0
            else:
                changed[k][...,20:] = 0
        for tag in ('full','blind','low'):
            one,two = [m.roll(z,tag,self.net) for z in (d,changed)]
            np.testing.assert_array_equal(one[...,:21],two[...,:21])

    def test_hidden_unpurchased(self):
        d = self.data
        chosen = m.roll(d,'full',self.net)
        addr = m.old.address(d,True)
        action = chosen[0,1]
        altered = dict(d,A=d['A'].copy(),B=d['B'].copy())
        for k,hidden in [('A',action!=addr),('B',action!=1-addr)]:
            altered[k][0,hidden] = (d[k][0,hidden]+1)%4
        np.testing.assert_array_equal(chosen[0,1], m.roll(altered,'full',self.net)[0,1])

    def test_low_rule(self):
        i = np.array([0])
        mem = m.Memory(1)
        for a,z,low in [(0,1,0),(1,0,1),(0,1,1),(1,0,0)]:
            mem.push(i,np.array([a]),np.array([z]),i,i,np.array([low],bool))
        self.assertEqual(mem.rule(i,i,True).item(),1)
        self.assertEqual(mem.rule(i,i,False).item(),0)

    def test_paired_continuations(self):
        d = self.data
        keep = np.arange(192)<d['S'][:,None]
        np.testing.assert_array_equal(m.old.address(d,True)!=m.old.address(d,False),~keep)
        observed = m.roll(d,'full',self.net)
        np.testing.assert_array_equal(observed[:,0][:,keep],observed[:,1][:,keep])

    def test_copy_mechanism(self):
        d = self.data
        for k in ('I','C'):
            tip = d[k]
            np.testing.assert_array_equal(tip[0]==d['phase'],tip[1]==d['phase'])
            bad = (tip[0]!=d['phase']) & (d['L']!=d['phase'])
            self.assertTrue((tip[0][bad]!=d['L'][bad]).all())
            if k=='C':
                self.assertTrue((tip[1][bad]==d['L'][bad]).all())

    def test_private_trajectory(self):
        d = self.data
        alt = dict(d,phase=d['phase'].copy(),confidence=d['confidence'].copy())
        alt['phase'][0] = 0
        alt['confidence'][0] = 0
        np.testing.assert_array_equal(m.roll(d,'full',self.net)[:,:,1:],
                                      m.roll(alt,'full',self.net)[:,:,1:])


if __name__ == '__main__':
    unittest.main()
