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
            self.assertEqual(k['code'],r.get('original',r['code']))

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


    def test_figure(self):
        from figure import figure
        import xml.etree.ElementTree as ET
        tree = figure(json.loads((ROOT/'shift/summary.json').read_text()))
        self.assertEqual(tree,(ROOT/'sensor.svg').read_text())
        self.assertEqual(len(ET.fromstring(tree).findall('.//{http://www.w3.org/2000/svg}circle')),8)

    def test_accounting(self):
        data = json.loads((ROOT/'summary.json').read_text())
        self.assertEqual(data['passed'],all(data['studies'].values()))
        for s in data['cohorts'].values():
            self.assertEqual(s['decisions'],128*10*48*12)
            self.assertEqual(s['growth']['chosen'],sum(s['future_steps']))
            self.assertLessEqual(s['rollback']['chosen'],s['rollback']['available'])
            self.assertAlmostEqual(sum(s['sensitivity'].values()),100*(s['switched'][1]-s['switched'][0]))

    def test_substitute(self):
        from shift import construct
        x = np.arange(10).reshape(1,10,1,1)
        full = dict(seeds=[1],width=[3],switch=[5],diag=x,proposal=x.repeat(5,axis=-1),loss=x)
        d = construct(full,('diag','proposal','loss'))
        np.testing.assert_array_equal(d['diag'].ravel(),[8,9,0,0,0,0])
        np.testing.assert_array_equal(d['loss'].ravel(),[8,9]*3)
        np.testing.assert_array_equal(d['proposal'][...,2].ravel(),[8,9,8,9,0,0])
        np.testing.assert_array_equal(d['proposal'][...,1].ravel(),[8,9]*3)

    def test_paired_eligibility(self):
        for part in ('test','confirm'):
            with np.load(ROOT/'shift'/(part+'.npz')) as d:
                q = d['route']
                self.assertEqual(q.shape,(128,6,48,3))
                pre = np.arange(48)<=d['switch'][:,None]
                for a in range(0,6,2):
                    np.testing.assert_array_equal(q[:,a][pre],q[:,a+1][pre])
                self.assertTrue(((q>=2).sum(2)<=16).all())
                self.assertFalse((q[:,:,0]==1).any())

    def test_supplement_is_separate(self):
        summary = json.loads((ROOT/'summary.json').read_text())
        self.assertEqual(len(summary['studies']),4)
        other = json.loads((ROOT/'shift/summary.json').read_text())
        self.assertEqual(summary['supplement_transfer'],all(other[p]['transfer'] for p in ('test','confirm')))


if __name__=='__main__':
    unittest.main()
