from itertools import permutations
import unittest

import numpy as np

from recheck import address_scores, budget_control, matching, t13


class Records(unittest.TestCase):
    def test_paid_address_and_rejection(self):
        # No payment, correct override, correct defence, missed repair, wrong override.
        L = np.array([3, 0, 0, 3, 0])
        truth = np.array([3, 1, 0, 2, 0])
        I = np.array([0, 1, 1, 2, 2])
        C = np.array([0, 3, 2, 2, 3])
        paid = np.array([False, True, True, True, True])
        role = np.array([0, 0, 1, 0, 1])
        code = np.array([-1, 2, 1, 1, 2])
        s, which = address_scores(L, truth, I, C, paid, role, code)
        self.assertAlmostEqual(s['net'], .6-.15*.8)
        self.assertAlmostEqual(s['auto'], .6-.15*.8)
        self.assertEqual(s['reject_right'], .5)
        self.assertEqual(s['reject_tip'], .5)
        np.testing.assert_array_equal(which[paid], [True, True, False, False])
        code[0] = 0
        with self.assertRaises(AssertionError):
            address_scores(L, truth, I, C, paid, role, code)

    def test_exact_budget_control(self):
        u = np.random.default_rng(16).normal(size=(4, 3, 4))
        actions = np.array([[0, 2, 3],[3, 1, 3],[2, 1, 3],[1, 0, 3]])
        proposal = np.array([[1, 2, 1],[2, 1, 2],[2, 1, 1],[1, 2, 1]])
        outcomes = []
        for j in range(3):
            for ordering in permutations([0,1,2,3]):
                quota = [int(a > 0) + int(a == 3) for a in actions[list(ordering), j]]
                outcomes.append(np.mean([u[i, j, [0, proposal[i, j], 3][k]]
                                         for i, k in enumerate(quota)]))
        self.assertAlmostEqual(budget_control(u, actions, proposal), np.mean(outcomes))

    def test_budget_strata(self):
        cells = [(0,1,2,8)]*3 + [(0,1,2,7),(0,2,1,8),(1,1,2,8)]
        flags = np.array([1,0,1,0,1,0], bool)
        delta = np.array([1., -2., 4., 7., -3., 9.])
        eligible, control, best = matching(cells, flags, delta)
        self.assertEqual(eligible.tolist(), [True]*3+[False]*3)
        exhaustive = [np.dot(x,delta[:3])-3 for x in permutations([1,0,1])]
        self.assertAlmostEqual(control.sum(), np.mean(exhaustive))
        self.assertAlmostEqual(best.sum(), max(exhaustive))

    def test_line_count(self):
        self.assertEqual(t13([.5]*13)['low'], .5)
        with self.assertRaises(AssertionError):
            t13([.5]*12)


if __name__ == '__main__':
    unittest.main()
