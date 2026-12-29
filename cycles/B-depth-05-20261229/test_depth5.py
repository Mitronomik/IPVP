"""Structural tests on seeds outside the scored sample."""
import itertools
import unittest
import numpy as np
import torch

import depth5 as d

eq = np.testing.assert_array_equal


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d.prev.setup()
        cls.seed = 950841
        cls.core, _ = d.d4.load_core(41001)
        cls.first, cls.second, _ = d.fit(cls.core, cls.seed, 2048, 60)
        cls.x, cls.y, cls.k, cls.fresh, _ = d.d4.draw(cls.seed, 11, 288)
        cls.p = d.forecast(cls.core, cls.x, cls.k, cls.fresh)

    def test_blind_before_packet(self):
        changed = d.forecast(self.core, self.x, self.k, -self.fresh)
        eq(changed[:, :2], self.p[:, :2])
        self.assertTrue((changed[:, 2:] != self.p[:, 2:]).any())
        for t in d.TARIFFS:
            a, proposal = d.choose(self.first, self.second, self.x, self.p, self.k, t)
            b, revised = d.choose(self.first, self.second, self.x, changed, self.k, t)
            eq(a[:, 3], b[:, 3])
            eq(proposal, revised)
            eq(a[proposal == 1], b[proposal == 1])

    def test_second_cannot_read_other_arm_or_final_forecast(self):
        for t in d.TARIFFS:
            a, proposal = d.choose(self.first, self.second, self.x, self.p, self.k, t)
            changed = self.p.copy()
            changed[np.arange(len(proposal)), 3-proposal] = np.nan
            changed[:, 3] = np.nan
            b, revised = d.choose(self.first, self.second, self.x, changed, self.k, t)
            eq(a, b)
            eq(proposal, revised)

    def test_only_purchased_observations(self):
        q = self.fresh.copy()
        q[np.arange(3) >= self.k[:, None]] *= -1
        self.assertTrue((q != self.fresh).any())
        eq(self.p, d.forecast(self.core, self.x, self.k, q))
        flip = self.x.copy()
        flip[:, 5] *= -1
        p = d.forecast(self.core, flip, self.k, self.fresh)
        eq(p[:, [0, 2]], self.p[:, [0, 2]])
        self.assertTrue((p[:, 1] != self.p[:, 1]).any())
        self.assertTrue((p[:, 3] != self.p[:, 3]).any())

    def test_first_and_second_ties_and_prices(self):
        f = torch.nn.Linear(11, 2).requires_grad_(False)
        g = torch.nn.Linear(14, 1).requires_grad_(False)
        for par in itertools.chain(f.parameters(), g.parameters()):
            par.zero_()
        a, proposal = d.choose(f, g, self.x, self.p, self.k, .08)
        eq(proposal, 1)
        eq(a[:, 0], 0)
        eq(a[:, 1], 1)
        f.bias.fill_(.01)
        b, _ = d.choose(f, g, self.x, self.p, self.k, .08)
        eq(b[:, 0], 1)
        g.bias.fill_(.01)
        c, _ = d.choose(f, g, self.x, self.p, self.k, .08)
        eq(c[:, 0], 3)
        eq(c[:, 3], 1)
        for t in d.TARIFFS:
            loss = .25 - (self.p.astype(float)-self.y[:, None])**2
            np.testing.assert_allclose(loss-d.value(self.p, self.y, t),
                                       np.tile([.01, .01+t, .01+t, .01+2*t], (len(self.y), 1)),
                                       rtol=0, atol=1e-12)

    def test_two_stage_rule_against_exhaustive_search(self):
        x, y, k, fresh, _ = d.d4.draw(self.seed, 3, 128)
        p = d.forecast(self.core, x, k, fresh)
        for t in d.TARIFFS:
            u = d.value(p, y, t)
            params, best = d.rule_params(x, k, p, u)
            v = u[:, :3].copy()
            for a in (1, 2):
                options = np.stack([np.where(abs(p[:, a]-.5) <= b, u[:, 3], u[:, a])
                                    for b in d.GRID])
                v[:, a] = np.where(abs(p[:, a]-.5) <= params[a+2], u[:, 3], u[:, a])
                self.assertAlmostEqual(options.mean(1).max(), v[:, a].mean(), places=12)
            def score(bound, c, i):
                act = np.where(abs(p[:, 0]-.5) > bound, 0,
                               np.where(abs(x[:, 5]) >= np.where(k == 1, c, i), 1, 2))
                return v[np.arange(len(y)), act].mean()
            brute = max(score(*b) for b in itertools.product(d.GRID, range(9), range(9)))
            self.assertAlmostEqual(best, brute, places=12)
            self.assertAlmostEqual(score(*params[:3]), brute, places=12)

    def test_equal_budget_and_executed_paths(self):
        _, block = d.line(self.seed, small=True)
        for panel, stage in [('base', 11), ('new', 12)]:
            a = block[panel+'_choices']
            paid = a[:, :, 0] != 0
            eq(a[:, :, 1]*paid, a[:, :, 0])
            eq(a[:, :, 2], 3*paid)
            eq(a[:, :, 3], block[panel+'_proposal']*paid)
            eq(a[:, :, 4], 0)
            eq(a[:, :, 5], np.repeat(a[:, 1:2, 0], 3, axis=1))
            for j, t in enumerate(d.TARIFFS):
                u = d.value(block[panel+'_p'], block[panel+'_y'], t)
                rng = np.random.default_rng([self.seed, stage*10+j])
                budget = d.K[a[:, j, 0]]
                for mean in block[panel+'_random'][j]:
                    q = rng.permutation(budget)
                    ref = np.where(q == 2, 3, np.where(q == 1, block[panel+'_proposal'][:, j], 0))
                    eq(np.sort(d.K[ref]), np.sort(budget))
                    self.assertAlmostEqual(u[np.arange(len(q)), ref].mean(), mean, places=12)

    def test_exact_replay(self):
        r, a = d.line(self.seed, small=True)
        q, b = d.line(self.seed, small=True)
        self.assertEqual(r, q)
        self.assertEqual(set(a), set(b))
        for k, v in a.items():
            eq(v, b[k], strict=True)


if __name__ == '__main__':
    unittest.main()
