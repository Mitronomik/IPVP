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
            self.assertEqual(s['primary_ticks'],128*48)
            self.assertEqual(s['growth']['chosen'],s['growth']['helped']+s['growth']['hurt'])
            self.assertLessEqual(s['terminal']['joint'],s['terminal']['helpful'])
            # Beating same-width training need not beat the other two actions.
            optimal_hits = s['growth']['optimal']-s['growth']['missed']
            self.assertGreaterEqual(optimal_hits,0)
            self.assertLessEqual(optimal_hits,s['growth']['helped'])

    def test_paired_prefix(self):
        from followup import summarize
        for part in ('test','confirm'):
            with np.load(ROOT/'paired'/(part+'.npz')) as file:
                d = dict(file)
            summarize(d)
            d['route'][0,2,0,0] = 100
            with self.assertRaises(AssertionError):
                summarize(d)

    def test_paired_windows(self):
        from followup import windows
        a = np.broadcast_to(np.arange(48),(3,48))
        b = np.array([3,5,11])
        np.testing.assert_array_equal(windows(a,b),b[:,None]+np.arange(6))

    def test_paid_budget(self):
        for part in ('test','confirm'):
            with np.load(ROOT/'paired'/(part+'.npz')) as d:
                q = d['route']
                self.assertEqual(q.shape,(128,3,48,5))
                self.assertTrue(((q[...,3]>=2).cumsum(-1)<=1+np.arange(48)//3).all())
                self.assertTrue(((q>=2).sum(2)<=16).all())
                self.assertFalse((q[:,:,0]==1).any())


if __name__=='__main__':
    unittest.main()
