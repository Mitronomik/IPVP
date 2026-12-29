from itertools import permutations
import unittest
import tempfile
from pathlib import Path
from compare_replay import compare

import numpy as np

from recheck import contributions, balanced_rule, accepted, budget_control, matching, t13


class Records(unittest.TestCase):
    def test_observation_threshold(self):
        L = np.array([0, 0, 3, 1])
        truth = np.array([1, 0, 2, 1])
        tip = np.array([1, 3, 2, 0])
        paid = np.array([False, True, True, True])
        conf = np.array([0., .75, .749999, 1.])
        np.testing.assert_array_equal(accepted(L,truth,tip,conf,paid), [False, True, True, True])

    def test_no_use_of_wrong_identity(self):
        truth = np.array([1, 2, 3, 0])
        L = np.zeros(4, int)
        wrong1 = np.array([0, 0, 0, 2])
        wrong2 = np.array([2, 3, 2, 1])
        paid = np.ones(4, bool)
        conf = np.array([.1, .2, .8, .8])
        np.testing.assert_array_equal(accepted(L,truth,wrong1,conf,paid),
                                      accepted(L,truth,wrong2,conf,paid))

    def test_rule_uses_only_previous_paid_results(self):
        zeros = np.zeros((1,5),dtype=int)
        a = np.array([[1, 0, 0, 0, 0]])
        b = np.ones_like(a)
        paid = np.array([[1, 0, 1, 1, 1]], bool)
        toss = np.array([[0, 0, 0, 0, 1]])
        # One low-confidence failure at 0, no observation, a failure at 1 and then a success at 0.
        advice = balanced_rule(a,b,zeros,zeros,zeros,paid,toss)
        np.testing.assert_array_equal(advice, [[0,-1,1,0,0]])
        other = a.copy()
        other[0,1] = 1
        np.testing.assert_array_equal(advice,balanced_rule(other,b,zeros,zeros,zeros,paid,toss))

    def test_rule_uses_twelve_paid_steps(self):
        zero = np.zeros((1,14),int)
        # One positive vote followed by twelve contributions summing to zero.
        tip = np.array([[0]+[0,0,0,1]*3+[0]])
        toss = zero.copy()
        toss[0,-1] = 1
        res = balanced_rule(tip,tip,zero,zero,zero,np.ones_like(zero,bool),toss)
        self.assertEqual(res[0,-1],1)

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

    def test_only_payment_changes(self):
        self.assertEqual(contributions(9,3,3,9),(6,0))

    def test_only_offer_changes(self):
        self.assertEqual(contributions(4,8,4,8),(0,-4))

    def test_interaction_shared(self):
        self.assertEqual(contributions(4,0,0,0),(2,2))
        self.assertEqual(contributions(4,2,7,-1),(-3,5))

    def test_encoded_arrays_and_tables(self):
        with tempfile.TemporaryDirectory() as name:
            a,b = Path(name)/'a',Path(name)/'b'
            for root in (a,b):
                root.mkdir()
                (root/'table.csv').write_text('val\n1\n')
            np.savez(a/'file.npz', x=np.array([2,4],dtype=np.int16))
            np.savez_compressed(b/'file.npz', x=np.array([2,4],dtype=np.int16))
            self.assertEqual(compare(a,b),1)
            (b/'table.csv').write_text('val\n2\n')
            with self.assertRaises(ValueError):
                compare(a,b)

    def test_mutated_repeat(self):
        with tempfile.TemporaryDirectory() as name:
            a,b = Path(name)/'a',Path(name)/'b'
            a.mkdir()
            b.mkdir()
            np.savez(a/'file.npz', x=np.array([1],dtype=np.int16))
            for z in (np.array([2],dtype=np.int16),np.array([1],dtype=np.int32)):
                np.savez(b/'file.npz',x=z)
                with self.assertRaises(AssertionError):
                    compare(a,b)
            np.savez(b/'file.npz',y=np.array([1],dtype=np.int16))
            with self.assertRaises(ValueError):
                compare(a,b)

    def test_line_count(self):
        self.assertEqual(t13([.5]*13)['low'], .5)
        with self.assertRaises(AssertionError):
            t13([.5]*12)


if __name__ == '__main__':
    unittest.main()
