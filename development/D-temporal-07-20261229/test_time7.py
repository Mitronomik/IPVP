"""Protocol tests with fabricated data and off-study seeds."""
from unittest import TestCase

import numpy as np
import torch

import time7 as m


class Cases(TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(879950)
        torch.set_num_threads(1)
        seed = 879950
        cls.gate = m.prior.network()
        cls.d = m.worlds(m.old.generate(seed, cls.gate, 300, 32), seed, 300)
        cls.net = m.network().eval()
        cls.address = m.roll(cls.d, 'trained', cls.net)

    def test_equal_counts_and_no_wrong_match(self):
        for tag in ('I', 'C'):
            d, z = self.d, self.d[tag]
            for mask in (d['buy'], ~d['buy']):
                hit = (z == d['phase']) & mask
                np.testing.assert_array_equal(hit.reshape(3, 2, 16, -1).sum(2), 6)
            self.assertTrue(np.all((z >= 0) & (z <= 3)))
            self.assertFalse(np.any((z[[0,2]] == d['L']) & (d['L'] != d['phase'])))
            np.testing.assert_array_equal(z[0] == d['phase'], z[1] == d['phase'])
        miss = (d['C'][1] != d['phase']) & (d['L'] != d['phase'])
        self.assertTrue(miss.any())
        self.assertTrue(np.all(d['C'][1][miss] == d['L'][miss]))

    def test_target_uses_only_fixed_threshold(self):
        x, y = m.sample(self.d, 0)
        x2, y2 = m.sample(self.d, 1)
        self.assertFalse(np.array_equal(x, x2))
        np.testing.assert_array_equal(y, y2)
        d = self.d
        which = d['coin'] == m.old.address(d, True)
        tip = np.where(which, d['I'][0], d['C'][0])
        outcome = np.where(d['confidence'] >= .75, d['L'], tip)
        np.testing.assert_array_equal(y.ravel(), (outcome == d['phase']).T[d['buy'].T])
        self.assertEqual(x.shape[1], 24)

    def test_threshold_and_price(self):
        d = dict(buy=np.array([0,1,1,1],bool), confidence=np.array([.1,.749,.75,.751]), L=np.ones(4))
        np.testing.assert_array_equal(m.answers(d, np.zeros(4)), [1,0,1,1])
        sets = dict(self.d)
        m.evaluate(sets, {tag:self.net for tag in m.NETS})
        metrics, lines = m.summarize(879950, sets)
        for row in metrics:
            self.assertAlmostEqual(row['accuracy']-row['reward'], .075)
        for row in lines:
            self.assertAlmostEqual(row['gain'], .5*(row['vs_I']+row['vs_C']))

    def test_address_precedes_current_data(self):
        z = {k:v.copy() for k,v in self.d.items()}
        for k in ('I','C','phase'):
            z[k][...,77:] = (z[k][...,77:] + 1) % 4
        z['confidence'].fill(.9)
        actual = m.roll(z, 'trained', self.net)
        np.testing.assert_array_equal(actual[..., :78], self.address[..., :78])

    def test_advice_from_hidden_address_never_read(self):
        for j, change in enumerate((False,True)):
            z = {k:v.copy() for k,v in self.d.items()}
            for s,key in enumerate(('I','C')):
                hidden = self.address[:,j] != (m.old.address(z,change) ^ s)
                z[key][hidden] = (z[key][hidden]+1)%4
            np.testing.assert_array_equal(m.roll(z,'trained',self.net)[:,j], self.address[:,j])

    def test_no_current_confidence(self):
        z = dict(self.d, confidence=.99-self.d['confidence'])
        np.testing.assert_array_equal(m.roll(z,'trained',self.net), self.address)

    def test_rule_uses_successful_repairs(self):
        h = m.old.Memory(2)
        i = np.arange(2)
        h.push(i, np.array([0,1]), np.zeros(2), np.ones(2))
        h.push(i, np.array([1,0]), np.zeros(2), np.zeros(2))
        np.testing.assert_array_equal(m.repairs(h,i,1-i), i)
        np.testing.assert_array_equal(h.rule(i,1-i), 1-i)

    def test_empty_memory_ties(self):
        for policy in m.NETS:
            z = m.roll(self.d, policy, torch.nn.Linear(24, 1))
            for i, t in enumerate(self.d['buy'].argmax(axis=1)):
                np.testing.assert_array_equal(z[:,:,i,t], self.d['coin'][i,t])

    def test_no_cross_trajectory_memory(self):
        z = {k:v.copy() for k,v in self.d.items()}
        for k in ('I','C'):
            z[k][:,1:] = z['L'][1:]
        actual = m.roll(z, 'trained', self.net)
        np.testing.assert_array_equal(actual[:,:,0], self.address[:,:,0])
