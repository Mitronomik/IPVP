from itertools import permutations
import unittest
import tempfile
from pathlib import Path
from compare_replay import compare

import numpy as np

from recheck import recommendations, accepted, matching, t13, substitute, within_one, split_gain, shapley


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

    def test_past_only(self):
        coins = np.array([[0,1,1,1,0]])
        paid = np.array([[1,0,1,1,1]],bool)
        z = np.array([[-1,999,1,1,-1]])
        rec = recommendations(z,paid,coins)
        np.testing.assert_array_equal(rec,np.tile([0,-1,1,1,0],(3,1,1)))

    def test_width_counts_purchases(self):
        z = np.array([[-9,0,1,1,0,1,1,1]])
        paid = z!=0
        rec = recommendations(z,paid,np.zeros_like(z))
        self.assertEqual(rec[:,:,-1].ravel().tolist(),[0,1,1])

    def test_32_tail(self):
        z = np.array([[100]+[-1]*33])
        rec = recommendations(z,np.ones_like(z,bool),np.zeros_like(z))
        self.assertEqual(rec[2,0,-2],0)
        self.assertEqual(rec[2,0,-1],1)

    def test_equivalence_requires_both_bounds(self):
        self.assertTrue(within_one(t13([.99]*13)))
        self.assertFalse(within_one(t13([1.]*13)))
        self.assertFalse(within_one(t13([-1.]*13)))
        self.assertFalse(within_one(t13([-3.,3.]*6+[0.])))

    def test_substitute_width(self):
        tips = np.array([[0,1,1],[1,1,0],[1,0,1]])
        np.testing.assert_array_equal(substitute(tips,np.array([4,32,12])),[0,0,0])

    def test_no_within_environment_information(self):
        call = np.array([[[True],[True]],[[False],[False]],[[True],[True]]])
        gain = np.array([[[1.],[2.]],[[-1.],[-2.]],[[7.],[6.]]])
        between,within = split_gain(call,gain)
        np.testing.assert_array_equal(within,0.)
        self.assertAlmostEqual(between[:2].mean(),.75)

    def test_no_difference_in_call_rates(self):
        call = np.array([[[True],[False]],[[False],[True]]])
        gain = np.array([[[1.],[-1.]],[[-1.],[1.]]])
        between,within = split_gain(call,gain)
        np.testing.assert_array_equal(between,0.)
        self.assertAlmostEqual(within.mean(),.5)

    def test_shapley_additive(self):
        # Ordered as full, minus P, minus Q, minus M, P, Q, M, constant.
        loss = np.array([3,5,4,7,8,9,6,10],float)
        np.testing.assert_allclose(shapley(loss),[2,1,4])

    def test_shapley_three_way_interaction(self):
        np.testing.assert_allclose(shapley(np.array([[0]+[3]*7])),[[1.,1.,1.]])

    def test_budget_strata(self):
        cells = [(0,1,2,8)]*3 + [(0,1,2,7),(0,2,1,8),(1,1,2,8)]
        flags = np.array([1,0,1,0,1,0], bool)
        delta = np.array([1., -2., 4., 7., -3., 9.])
        eligible, control, best = matching(cells, flags, delta)
        self.assertEqual(eligible.tolist(), [True]*3+[False]*3)
        exhaustive = [np.dot(x,delta[:3])-3 for x in permutations([1,0,1])]
        self.assertAlmostEqual(control.sum(), np.mean(exhaustive))
        self.assertAlmostEqual(best.sum(), max(exhaustive))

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
