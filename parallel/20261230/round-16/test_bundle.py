import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from xml.etree import ElementTree
from verify import check,digest,ORDER,ROOT
from compare_replay import compare
from plot import render


class Bundle(unittest.TestCase):
    def test_pinned_design(self):
        plan = json.loads((ROOT/'sources.json').read_text())
        info = json.loads((ROOT/'studies.json').read_text())
        self.assertEqual(list(s['id'] for s in info),ORDER)
        for k,r in zip(plan['studies'],info,strict=True):
            self.assertEqual(plan['branches'][r['branch']]['sha'],r['base'])
            self.assertEqual(k['plan'],r['protocol'])
            self.assertEqual(k['code'],r['code'])

    def test_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d/'a').write_bytes(b'data')
            good = digest(b'data')+'  a\n'
            (d/'SHA256SUMS').write_text(good)
            self.assertEqual(check(d,digest(good.encode())),{'a'})
            for wrong in ('',good+good,digest(b'data')+'  ../a\n',digest(b'x')+'  a\n'):
                (d/'SHA256SUMS').write_text(wrong)
                with self.assertRaises(ValueError):
                    check(d)

    def test_replay(self):
        with tempfile.TemporaryDirectory() as a,tempfile.TemporaryDirectory() as b:
            x,y = Path(a),Path(b)
            np.savez(x/'x.npz',a=[1])
            for bad in ({'a':[0]},{'a':[1.]},{'a':[[1]]},{'b':[1]}):
                np.savez(y/'x.npz',**bad)
                with self.assertRaises((ValueError,AssertionError)):
                    compare(x,y)
            np.savez(y/'x.npz',a=[1])
            self.assertEqual(compare(x,y),1)

    def test_plot_and_accounting(self):
        data = json.loads((ROOT/'summary.json').read_text())
        life = data['life']
        diag = json.loads((ROOT/'diagnostics.json').read_text())
        self.assertEqual(len(data['studies']),4)
        self.assertEqual(data['studies']['Life-H16']['primary'],life['primary'])
        self.assertEqual(sum(r['n'] for r in life['paths'].values()),768)
        self.assertEqual(sum(r['grow'] for r in life['paths'].values()),life['counts']['grew'])
        for key,row in diag['by_path'].items():
            self.assertEqual(row['n'],life['paths'][key]['n'])
            self.assertEqual(row['changes'],row['fixes']+row['breaks'])
            self.assertAlmostEqual(row['net']*768,life['paths'][key]['delta_sum'])
        gain = life['main']['immediate']['mean']
        self.assertAlmostEqual(life['decision_gain']+life['resource_effect'],gain)
        self.assertAlmostEqual(diag['paid_vs_direct']['net'],gain)
        self.assertEqual(diag['stop_before_first_trial']['n'],life['counts']['tested'])
        self.assertEqual(diag['stop_after_first_trial']['n'],life['paths']['TT']['n'])
        ElementTree.fromstring(render(data))
        self.assertEqual(render(data),(ROOT/'choices.svg').read_text())


if __name__=='__main__':
    unittest.main()
