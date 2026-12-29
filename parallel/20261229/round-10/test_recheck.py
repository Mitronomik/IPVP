from itertools import permutations
import unittest
import tempfile
from pathlib import Path
from compare_replay import compare

import numpy as np

from recheck import components, recommendations, accepted, matching, t13
from aligned import signs
from verify import validate_recovery, digest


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

    def test_payment_decomposition(self):
        a,b = np.array([1,1,0,0],bool),np.array([1,0,1,0],bool)
        self.assertEqual(components(a,b,np.array([0.,-2.,1.,0.])),(-.5,.25))
        with self.assertRaises(AssertionError):
            components(a,b,np.ones(4))

    def test_sign_test(self):
        self.assertEqual(signs([0]*13)['p_sign'],1.)
        self.assertEqual(signs([1]*12+[-1])['p_bonferroni'],15*28/8192)
        self.assertEqual(signs([1]*2+[0]*3)['p_sign'],.5)

    def test_recovery_scope(self):
        records = {f'results/{k}':bytes([k]) for k in range(30)}
        before = '\n'.join(digest(v)+'  '+k for k,v in records.items())
        records.update({'before-recovery.sha256':before.encode(),
                        'registered/time10.py':b'        checks[w] = check\n',
                        'time10.py':b'        checks[w] = {k: bool(v) for k, v in check.items()}\n',
                        'results/summary.json':b'{}', 'recovery.log':digest(b'{}').encode()})
        validate_recovery(records.__getitem__)
        for key in ('time10.py','results/2','results/summary.json'):
            records[key]+=b'!'
            with self.assertRaises(ValueError):
                validate_recovery(records.__getitem__)
            records[key]=records[key][:-1]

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
