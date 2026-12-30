import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from verify import check,digest,ORDER,ROOT
from compare_replay import compare


class Bundle(unittest.TestCase):
    def test_pinned_design(self):
        plan = json.loads((ROOT/'sources.json').read_text())
        info = json.loads((ROOT/'studies.json').read_text())
        self.assertEqual(list(s['id'] for s in info),ORDER)
        for k,r in zip(plan['studies'],info,strict=True):
            self.assertEqual(plan['heads'][r['branch']]['sha'],r['base'])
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


    def test_accounting(self):
        data = json.loads((ROOT/'summary.json').read_text())
        self.assertEqual(data['passed'],all(data['studies'].values()))
        for s in data['cohorts'].values():
            self.assertEqual(s['decisions'],128*12*8*14)
            self.assertEqual(sum(s['depth_choices']),128*4*6)
            self.assertTrue(0<=s['joint']<=1)
            self.assertLessEqual(s['omitted']['hits'],s['omitted']['optimal'])
            self.assertEqual(s['growth']['hits']+s['growth']['missed'],s['growth']['optimal'])
