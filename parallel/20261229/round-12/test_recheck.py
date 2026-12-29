"""Exercise the independent scoring rules and provenance checks."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from xml.etree import ElementTree

import numpy as np

from compare_replay import compare
from plot import render
from recheck import chance, estimate, holm, rates
from verify import check

ROOT = Path(__file__).resolve().parent


class Contrasts(unittest.TestCase):
    def test_family_and_direction(self):
        rows = holm({
            'first': dict(p=.010, low=.05),
            'second': dict(p=.011, low=-.04),
            'third': dict(p=.012, low=.1, series_won=1),
            'fourth': dict(p=.051, low=.01),
        })
        self.assertEqual([r['holm'] for r in rows.values()], [.04,.04,.04,.051])
        self.assertEqual([k for k,r in rows.items() if r['passed']], ['first'])

    def test_zero_effect_is_not_a_win(self):
        e = estimate(np.zeros(13))
        self.assertEqual((e['p'],e['low'],e['high'],e['positive']), (1,0,0,0))

    def test_no_pseudoreplication(self):
        for x in (np.zeros(26),np.zeros((13,2)),np.full(13,np.nan)):
            with self.assertRaises(AssertionError):
                estimate(x)

    def test_direction_conditions_on_accepted_changes(self):
        r = dict(base=np.zeros(4,int),candidate=np.ones(4,int),
                 allowed=np.array([True,False,True,True]),delta_mse=np.array([1.,-.1,0.,1e-12]))
        table = rates(r)
        self.assertAlmostEqual(table[0,1],2/3)
        self.assertEqual(table[1,0],.5)

    def test_permutation_preserves_cost_direction_and_trajectory(self):
        r = dict(base=np.zeros(97,int),candidate=np.ones(97,int),
                 delta_cost=np.ones(97),delta_mse=np.ones(97))
        r['delta_mse'][0] = -1
        r['delta_cost'][2] = 2
        r['candidate'][3] = 2
        possible = np.isin(np.arange(97),[0,1,2,3,96])
        chosen = np.isin(np.arange(97),[0,2,3,96])
        gain, movable, effective = chance(r,possible,chosen)
        np.testing.assert_array_equal(gain[:2], [.5,.5])
        self.assertFalse(gain[2:].any())
        self.assertEqual((movable,effective),(1,1))
        with self.assertRaises(AssertionError):
            chance(r,~possible,chosen)


class Integrity(unittest.TestCase):
    def test_manifest_rejects_replaced_and_repeated_entries(self):
        line = hashlib.sha256(b'pass').hexdigest()+'  a\n'
        files = {'SHA256SUMS':line.encode(),'a':b'pass'}
        self.assertEqual(check(files.__getitem__),1)
        with self.assertRaises(ValueError):
            check(files.__getitem__,expected='0'*64)
        files['a'] = b'fail'
        with self.assertRaises(ValueError):
            check(files.__getitem__)
        files['a'] = b'pass'
        files['SHA256SUMS'] *= 2
        with self.assertRaises(ValueError):
            check(files.__getitem__)

    def test_replay_rejects_dtype_or_table_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            a,b = [Path(tmp)/i for i in ('a','b')]
            for d in (a,b):
                d.mkdir()
                np.savez(d/'data.npz',v=np.ones(2,np.int64))
                (d/'metrics.csv').write_text('v\n1\n')
            self.assertEqual(compare(a,b),1)
            (b/'metrics.csv').write_text('v\n0\n')
            with self.assertRaises(ValueError):
                compare(a,b)
            (b/'metrics.csv').write_bytes((a/'metrics.csv').read_bytes())
            np.savez(b/'data.npz',v=np.ones(2,np.int32))
            with self.assertRaises(AssertionError):
                compare(a,b)

    def test_temporal_denominators_and_fork_delays(self):
        study = json.loads((ROOT/'summary.json').read_text())['D-temporal-12']
        for name in ('stay','return'):
            total = study['events'][name+'_0']
            self.assertEqual(total['steps'],13*2*96*76)
            for k,v in total.items():
                self.assertEqual(sum(study['events'][name+'_'+str(d)][k] for d in (4,12,24)),v)
            gain = (total['fixed'] - total['spoiled']) / total['steps']
            self.assertAlmostEqual(gain,study['estimates']['strong'][name+'_vs_one']['mean'])

    def test_svg_uses_all_seven_estimates(self):
        s = json.loads((ROOT/'summary.json').read_text())
        pic = render(s)
        self.assertEqual(pic,(ROOT/'effects.svg').read_text())
        self.assertEqual(len(ElementTree.fromstring(pic).findall('.//{*}circle')),7)


if __name__ == '__main__':
    unittest.main()
