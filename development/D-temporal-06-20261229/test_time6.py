"""Checks on synthetic inputs only. No scored training data."""
from unittest import TestCase
import numpy as np
import torch
import time6 as study


class TestStudy(TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(869999)
        torch.set_num_threads(1)
        cls.d = study.generate(869999, study.prior.network(), 300, 32)
        cls.nets = {'select': torch.nn.Linear(24, 1), 'adopt': torch.nn.Linear(26, 2)}

    def test_equal_both_strata(self):
        for k in ('I', 'C'):
            for flag in (True, False):
                hit = (self.d[k] == self.d['phase']) & (self.d['buy'] == flag)
                np.testing.assert_array_equal(hit.reshape(2, 16, -1).sum(1), 6)

    def test_feedback_memory(self):
        m = study.Memory(32)
        rng = np.random.default_rng(869971)
        truth = [[] for _ in range(32)]
        for t in range(120):
            i = np.flatnonzero(rng.random(32) < .6)
            a, same, right = rng.integers(2, size=(3, len(i)), dtype=np.int8)
            m.push(i, a, same, right)
            for row, token in zip(i, 4*a+same+2*right):
                truth[row].append(token)
        for j, width in enumerate([4, 12, 32]):
            target = np.stack([np.bincount(v[-width:], minlength=8) for v in truth])
            np.testing.assert_array_equal(target, m.counts[:, :8, j])

    def test_disagree_rule(self):
        m = study.Memory(3)
        idx = np.arange(3)
        m.push(idx, np.array([0, 1, 1]), np.array([0, 1, 0]), np.array([1, 0, 0]))
        np.testing.assert_array_equal(m.rule(idx, idx % 2), [0, 0, 1])

    def test_address_cannot_see_current_data(self):
        d = self.d
        z = {k:v.copy() for k,v in d.items()}
        for k in ('phase', 'L', 'I', 'C'):
            z[k][:, 85:] = (z[k][:, 85:] + (k != 'L')) % 4
        z['confidence'][:, 85:] = 0.
        original = study.roll(d, self.nets, True, 'net')
        edited = study.roll(z, self.nets, True, 'net')
        np.testing.assert_array_equal(original[:, :85], edited[:, :85])
        np.testing.assert_array_equal(original[:, 85] % 2, edited[:, 85] % 2)

    def test_unobserved_readings(self):
        baseline = study.roll(self.d, self.nets, True, 'net')
        address = study.address(self.d, True)
        z = {k:v.copy() for k,v in self.d.items()}
        for j,k in enumerate(('I', 'C')):
            mask = (baseline < 0) | (baseline % 2 != (address ^ j))
            z[k][mask] = (z[k][mask]+1) % 4
        np.testing.assert_array_equal(study.roll(z, self.nets, True, 'net'), baseline)

    def test_confidence_not_in_selection(self):
        z = dict(self.d, confidence=1-self.d['confidence'])
        baseline = study.roll(self.d, self.nets, True, 'net')
        edited = study.roll(z, self.nets, True, 'net')
        np.testing.assert_array_equal(baseline % 2, edited % 2)

    def test_other_lives(self):
        z = {k:v.copy() for k,v in self.d.items()}
        z['phase'][1:] = 0
        z['buy'][1:] = ~z['buy'][1:]
        baseline = study.roll(self.d, self.nets, True, 'net')
        edited = study.roll(z, self.nets, True, 'net')
        np.testing.assert_array_equal(baseline[0], edited[0])

    def test_controlled_pairs(self):
        z = dict(self.d)
        study.evaluate(z, self.nets)
        self.assertTrue(np.all((z['action'] < 0) == ~z['buy']))
        self.assertTrue(np.all(z['action'][:, 2] % 2 == np.where(z['buy'], z['coin'], 1)))
        fixed = study.address(z, False)
        changed = study.address(z, True)
        np.testing.assert_array_equal(fixed != changed, np.arange(192) >= z['S'][:, None])
