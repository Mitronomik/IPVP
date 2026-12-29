"""Small interventions on a separate random stream. No saved test data required."""
import unittest
import numpy as np
import torch

import time5 as t


class SelectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(859996)
        cls.gate = t.prior.network().eval()
        cls.net = t.network().eval()
        cls.data = t.generate(859996, cls.gate, False, 16)
        cls.data['buy'] = t.prior.rng(859996, 400).random((16, t.T)) < .55

    def test_equal_precision(self):
        d = self.data
        right = d['L'] == d['phase']
        i, c = [np.sum((d[k] == d['phase']).reshape(2, 8, -1), 1) for k in ('I', 'C')]
        np.testing.assert_array_equal(i, c)
        duplicated = ~right & (d['C'] != d['phase'])
        self.assertTrue(duplicated.any())
        np.testing.assert_array_equal(d['C'][duplicated], d['L'][duplicated])
        self.assertTrue(np.all(c <= 8))

    def test_memory_by_hand(self):
        rng = np.random.default_rng(859993)
        actions = rng.integers(2, size=48)
        feedback = rng.integers(4, size=48)
        mem = t.Memory(2)
        for k in range(48):
            mem.push(np.array([1]), actions[k:k+1], feedback[k:k+1])
            saved = mem.read()
            self.assertTrue((saved[0] == 0).all())
            for j, width in enumerate((4, 12, 32)):
                sl = slice(max(k+1-width, 0), k+1)
                ix = 4*actions[sl]+feedback[sl]
                truth = np.bincount(ix, minlength=8)/np.sqrt(width)
                np.testing.assert_allclose(saved[1].reshape(2, 3, 4)[:, j].ravel(), truth, rtol=2e-7)

    def test_hidden_training_sensor(self):
        d = self.data
        choose_i = d['buy'] & (t.address(d, True) == d['coin'])
        choose_c = d['buy'] & ~choose_i
        changed = dict(d, I=(d['I']+(~choose_i)) % 4, C=(d['C']+(~choose_c)) % 4)
        self.assertEqual(t.digest(t.collect(d)), t.digest(t.collect(changed)))

    def test_hidden_eval_sensor_and_relabeling(self):
        d = self.data
        observed = t.roll(d, self.net, True, 'net')
        choose_i = d['buy'] & (t.address(d, True) == observed)
        choose_c = d['buy'] & ~choose_i
        hidden = dict(d, I=(d['I']+(~choose_i)) % 4, C=(d['C']+(~choose_c)) % 4)
        np.testing.assert_array_equal(observed, t.roll(hidden, self.net, True, 'net'))
        relabeled = dict(d, start=1-d['start'], coin=1-d['coin'])
        np.testing.assert_array_equal(np.where(d['buy'], 1-observed, -1),
                                      t.roll(relabeled, self.net, True, 'net'))

    def test_no_current_or_future_feedback(self):
        d = self.data
        alt = dict(d)
        for k in ('I', 'C', 'phase', 'L'):
            alt[k] = d[k].copy()
            alt[k][:, 88:] = (alt[k][:, 88:] + (2 if k == 'phase' else 1)) % 4
        a, b = [t.roll(z, self.net, True, 'net') for z in (d, alt)]
        np.testing.assert_array_equal(a[:, :89], b[:, :89])
        self.assertTrue((a[:, 89:] != b[:, 89:]).any())

    def test_empty_is_coin(self):
        d = self.data
        np.testing.assert_array_equal(t.roll(d, self.net, True, 'empty'),
                                      np.where(d['buy'], d['coin'], -1))

    def test_stable_prefix(self):
        d = self.data
        pre = np.arange(t.T) < d['S'][:, None]
        for kind in t.SELECTORS:
            np.testing.assert_array_equal(t.roll(d, self.net, True, kind)[pre],
                                          t.roll(d, self.net, False, kind)[pre])

    def test_recovery_horizon(self):
        choices = np.zeros((4, 45), dtype=bool)
        choices[0, :6] = 1
        choices[1, 26:32] = 1
        choices[2, 27:33] = 1
        available = np.ones_like(choices)
        available[-1, 28:] = 0
        self.assertEqual(t.delays(choices, available), dict(by32=.5, incomplete=1, delay32=26.))


if __name__ == '__main__':
    unittest.main()
