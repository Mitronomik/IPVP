"""Non-scoring tests for information access, matched training and measurement."""
import itertools
import unittest
from unittest.mock import patch
import numpy as np
import torch

import depth6 as d
import latency

eq = np.testing.assert_array_equal


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d.d5.prev.setup()
        cls.seed = 946011
        cls.rows, cls.z = d.line(cls.seed, small=True)
        cls.core, _ = d.d4.load_core(41001)
        cls.mentor, cls.params, _ = d.teacher(45001)
        cls.models = [d.restore(cls.z, 'student_', 4), cls.mentor, d.restore(cls.z, 'direct_', 4)]

    def test_equal_init_and_shape(self):
        (student, direct), _ = d.train(self.core, self.mentor, self.seed, 128, 0)
        for left, right in zip(student, direct):
            for a, b in zip(left.parameters(), right.parameters()):
                self.assertTrue(torch.equal(a, b))
        sizes = [sum(v.numel() for m in arm for v in m.parameters()) for arm in self.models]
        self.assertEqual(sizes, [123, 723, 123])

    def test_distillation_not_affected_by_outcome_targets(self):
        def trained():
            return d.train(self.core, self.mentor, self.seed, 512, 16)[1]
        a = trained()
        value = d.d5.value
        with patch.object(d.d5, 'value', lambda p, y, t: value(p, 1-y, t)):
            b = trained()
        for k in a:
            if k.startswith('student_') or k.endswith('_action'):
                eq(a[k], b[k], strict=True)
        for m in ('first','second'):
            self.assertFalse(np.array_equal(a['direct_'+m+'_loss'], b['direct_'+m+'_loss']))

    def test_student_responds_to_teacher_only(self):
        frozen, _, _ = d.teacher(45001)
        _, a = d.train(self.core, frozen, self.seed, 512, 16)
        for m in frozen:
            m[2].bias.add_(1)
        _, b = d.train(self.core, frozen, self.seed, 512, 16)
        for k in a:
            if k.startswith('direct_') or k.endswith('_action'):
                eq(a[k], b[k], strict=True)
        for m in ('first','second'):
            self.assertFalse(np.array_equal(a['student_'+m+'_loss'], b['student_'+m+'_loss']))

    def test_no_access_to_hidden_observations(self):
        x, p, k, f = [self.z['base_'+name] for name in ('x', 'p', 'offer', 'fresh')]
        masked = f.copy()
        masked[np.arange(3) >= k[:, None]] *= -1
        eq(p, d.d5.forecast(self.core, x, k, masked))
        updated = d.d5.forecast(self.core, x, k, -f)
        self.assertTrue((updated[:, 2] != p[:, 2]).any())
        for nets in self.models:
            for t in d.T:
                a, proposal = d.d5.choose(*nets, x, p, k, t)
                b, other = d.d5.choose(*nets, x, updated, k, t)
                eq(proposal, other)
                eq(a[:, 3], b[:, 3])
                eq(a[proposal == 1], b[proposal == 1])
                censored = p.copy()
                censored[:, 3] = np.nan
                censored[np.arange(len(x)), 3-proposal] = np.nan
                c, again = d.d5.choose(*nets, x, censored, k, t)
                eq(a, c)
                eq(proposal, again)

    def test_quota_expectation_against_exhaustive_permutations(self):
        n = 5
        choices = self.z['base_choices'][:n].copy()
        choices[:, :, 0] = np.array([0, 1, 2, 3, 3])[:, None]
        prop = self.z['base_proposal'][:n]
        p, y = self.z['base_p'][:n], self.z['base_y'][:n]
        row = d.summarize(self.seed, 'base', y, p, choices, prop)
        values = []
        for j, t in enumerate(d.T):
            u = d.d5.value(p, y, t)
            for q in itertools.permutations([0, 1, 1, 2, 2]):
                a = np.where(np.array(q) == 2, 3, prop[:, j]*q)
                values.append(u[np.arange(n), a].mean())
        self.assertAlmostEqual(row['reward_student'] - row['vs_random'], np.mean(values), places=13)

    def test_timing_uses_same_policy(self):
        for size in (1, 256):
            chunks, truth = latency.prepare(self.z, size)
            for i, nets in enumerate(self.models):
                weights = latency.parameters(nets)
                chosen = np.concatenate([latency.mlp(x, weights) for x in chunks])
                eq(chosen, truth[:, i])
            eq(np.concatenate([latency.rule(x, self.params) for x in chunks]), truth[:, 3])

    def test_cost_and_blind(self):
        for row in self.rows:
            a = self.z[row['panel']+'_choices']
            eq(a[:, :, 7], np.repeat(a[:, 1:2, 0], 3, axis=1))
            for i, (name, width) in enumerate(zip(d.ARMS, d.WIDTHS)):
                cost = np.where(a[:, :, i] > 0, 28, 13).mean()*width
                self.assertAlmostEqual(row['mac_'+name], cost)
                self.assertAlmostEqual(row['reward_'+name] - cost*.01/288, row['charged_'+name])

    def test_identical_replay(self):
        rows, archive = d.line(self.seed, small=True)
        self.assertEqual(rows, self.rows)
        for k, v in self.z.items():
            eq(v, archive[k], strict=True)


if __name__ == '__main__':
    unittest.main()
