"""Boundary conditions in the independent analysis and bundle reader."""
from pathlib import Path
import tempfile
import unittest
import json
import numpy as np
from recheck import estimate, fits, holm
from compare_replay import compare
from compare_scores import match
from verify import check, digest, local
from plot import render


class Scoring(unittest.TestCase):
    def test_constant_effects(self):
        for n in (13,48):
            self.assertEqual(estimate([0]*n,n)['p'],1.)
            self.assertEqual(estimate([1]*n,n)['p'],0.)
            self.assertFalse(fits({'x':estimate([-1]*n,n)}))

    def test_unit_of_analysis(self):
        for arr in ([0]*12,[0]*26,[0]*12+[np.nan]):
            with self.assertRaises(AssertionError):
                estimate(arr)

    def test_monotonic_holm(self):
        fam = {k:dict(p=v,low=1) for k,v in zip('abc',[.018,.02,.023])}
        self.assertFalse(fits(fam))
        for row in fam.values():
            self.assertAlmostEqual(row['holm'],.054)
            self.assertFalse(row['passed'])

    def test_series_and_strict_threshold(self):
        for x,n,good in ((.5,3,False),(.51,1,False),(.51,2,True)):
            row = dict(low=x,series_won=n,target=.5,p=.05)
            self.assertEqual(holm({'resume':row})['resume']['passed'],good)

    def test_comparison_rejects_mismatches(self):
        with self.assertRaises(ValueError):
            match(True,1)
        with self.assertRaises(AssertionError):
            match({'low':-.01},{'low':.01})

    def test_joint_rule(self):
        data = json.loads(Path(__file__).with_name('summary.json').read_text())
        self.assertEqual([k for k in data if data[k]['primary']],['B-depth-14'])
        self.assertFalse(any(row['practical'] for row in data.values()))
        life = data['Life-H14']['counts']
        self.assertLessEqual(life['successful'],life['possible'])
        self.assertLessEqual(life['possible'],life['fresh_chance'])
        self.assertLessEqual(life['switch'],life['waited'])
        self.assertEqual(life['switch'],life['resume']+life['stable'])
        self.assertEqual(render(data),Path(__file__).with_name('effects.svg').read_text())


class Archive(unittest.TestCase):
    def test_pins(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'x').write_bytes(b'ok')
            code = digest(b'ok')
            manifest = root/'SHA256SUMS'
            line = code+'  x\n'
            manifest.write_text(line)
            self.assertEqual(check(local(root),digest(line.encode())),1)
            for bad in ('',line+line,code+'  ../x\n',digest(b'bad')+'  x\n'):
                manifest.write_text(bad)
                with self.assertRaises(ValueError):
                    check(local(root))

    def test_replay_keys_values_types_count(self):
        with tempfile.TemporaryDirectory() as a,tempfile.TemporaryDirectory() as b:
            x,y = Path(a),Path(b)
            np.savez(x/'x.npz',val=[1])
            for bad in ({'other':[1]},{'val':[1.]},{'val':[0]}):
                np.savez(y/'x.npz',**bad)
                with self.assertRaises((ValueError,AssertionError)):
                    compare(x,y)
            np.savez(y/'x.npz',val=[1])
            self.assertEqual(compare(x,y),1)
            (y/'extra').write_text('extra')
            with self.assertRaises(ValueError):
                compare(x,y)


if __name__=='__main__':
    unittest.main()
