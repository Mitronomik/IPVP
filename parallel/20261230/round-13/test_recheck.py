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
from recheck import balance, estimate, holm, permute, CONTRASTS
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

    def test_permutation_matches_cost_direction_status_and_trajectory(self):
        v = np.zeros(97,int)
        c = np.ones(97,int)
        c[3] = 2
        fee = np.ones(97,int)
        fee[2] = 2
        h = np.zeros(97,bool)
        h[4:96] = True
        chosen = np.isin(np.arange(97),[0,2,3,96])
        delta = np.ones(97)
        delta[0] = -1
        effects, mixed = permute(v,c,fee,h,chosen,delta)
        self.assertEqual(mixed.sum(),1)
        self.assertTrue(mixed[0])
        np.testing.assert_array_equal(effects[:2],[.5,.5])
        self.assertFalse(effects[2:].any())
        with self.assertRaises(AssertionError):
            permute(v,v,fee,h,chosen,delta)

    def test_balance_counts_losses_and_missed_value(self):
        gain = np.array([3.,-4.,0.,9.,0.])
        avail = np.array([1,1,1,1,0])
        data = balance(avail,np.array([1,1,1,0,0]),gain)
        self.assertEqual([data[k] for k in ['n','available','taken','better','worse','same','missed']],[5,4,3,1,1,1,1])
        self.assertAlmostEqual(data['net'],-.2)
        with self.assertRaises(AssertionError):
            balance(avail,np.ones(5,bool),gain)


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

    def test_all_ordered_pairs_and_time_segments(self):
        study = json.loads((ROOT/'summary.json').read_text())['D-temporal-13']
        self.assertEqual(len(set(CONTRASTS)),6)
        for key in CONTRASTS:
            total = study['events']['all_'+key]
            self.assertEqual(total['steps'],13*2*96*76)
            for k,v in total.items():
                self.assertEqual(sum(study['events'][tag+key][k] for tag in ('first16_','last60_')),v)
            gain = (total['fixed'] - total['spoiled']) / total['steps']
            self.assertAlmostEqual(gain,study['estimates']['strong'][key]['mean'])

    def test_separate_relative_and_absolute_purchase_results(self):
        d = json.loads((ROOT/'sensitivity.json').read_text())['purchases']
        self.assertEqual(d['relative_win'],d['relative_win_profitable']+d['relative_win_negative'])
        self.assertLessEqual(d['relative_win']+d['relative_tie'],d['different'])
        self.assertLessEqual(d['different'],d['pairs'])

    def test_routing_cost_decomposition(self):
        study = json.loads((ROOT/'sensitivity.json').read_text())['routing']
        for row in study.values():
            self.assertAlmostEqual(row['gain'],row['mse_gain']+row['fixed_saved']+row['search_saved'])
            self.assertAlmostEqual(row['mse_gain'],row['remaining_mse_gain']+row['large_mse_contribution'])

    def test_svg_uses_nine_estimates(self):
        s = json.loads((ROOT/'summary.json').read_text())
        pic = render(s)
        self.assertEqual(pic,(ROOT/'effects.svg').read_text())
        self.assertEqual(len(ElementTree.fromstring(pic).findall('.//{*}circle')),9)


if __name__ == '__main__':
    unittest.main()
