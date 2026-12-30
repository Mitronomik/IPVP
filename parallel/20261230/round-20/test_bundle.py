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
            self.assertEqual(s['cases'],128*3*4)
            self.assertEqual(s['declines'],sum(t['n'] for t in s['override_by_cause'].values()))
            self.assertLessEqual(s['correct_actions'],s['cases']-s['declines'])
            self.assertAlmostEqual(s['override']['gain']*s['declines']/s['cases'],s['J']['full']-s['always_correcting_J'])
            self.assertGreaterEqual(s['oracle_gap'],0.)

    def test_temporal_order(self):
        from noise import evaluate
        # The correct history changes on every tick. A flattened mask would reorder the targets.
        cause = np.array([[[1,0,2,1],[2,1,0,2],[0,2,1,0]]])
        target = np.array([[0,1,2,3]])
        nodes = np.broadcast_to(target[:,None,:,None],(1,3,4,2))
        d = dict(cause=cause,target=target,dnode=nodes,angle=target,predicted=cause,
                 forced_cost=nodes,cost=nodes,route=cause)
        self.assertEqual(evaluate(d)[0]['address'],[4,4,4])

    def test_paired_transfer(self):
        from collect import supplemental
        s = json.loads((ROOT/'summary.json').read_text())
        for name in ('test','confirm'):
            self.assertEqual(supplemental(name),s['supplement'][name])


if __name__=='__main__':
    unittest.main()
