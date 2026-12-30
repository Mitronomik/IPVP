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
            self.assertEqual(s['cases'],128*3*48)
            self.assertEqual(s['changes'],s['helped']+s['hurt'])
            self.assertLessEqual(s['helpful_growth'],s['growth'])

    def test_unequal_histories(self):
        from followup import windows
        x = np.zeros((2,3,48,1))
        x[0,2,17:23] = 1
        x[1,0,40:46] = 1
        down,up = windows(x,np.array([[11,29],[15,34]]))
        np.testing.assert_array_equal(down[:,0],[1,0])
        np.testing.assert_array_equal(up[:,0],[0,1])

    def test_price(self):
        for part in ('test','confirm'):
            with np.load(ROOT/'transfer'/(part+'.npz')) as d:
                q = d['route']
                self.assertEqual(q.shape,(128,3,48,5))
                self.assertTrue(((q[...,3]>=2).cumsum(-1)<=1+np.arange(48)//3).all())
                self.assertTrue(((q[...,4]>=2)==(np.arange(48)%3==0)).all())
                self.assertFalse((q[:,:,0]==1).any())


if __name__=='__main__':
    unittest.main()
