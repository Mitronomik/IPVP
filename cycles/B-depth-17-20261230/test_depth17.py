"""Synthetic fixtures only. Do not load test or training examples."""
from pathlib import Path
import tempfile
import unittest
import numpy as np
from scipy import stats
import audit17
import depth17 as d


class PairedTests(unittest.TestCase):
    def test_constant_contrasts(self):
        rows = d.family({'tie':np.zeros(12),'up':np.ones(12),'down':-np.ones(12)})
        self.assertEqual(rows['tie']['holm'],1.)
        self.assertEqual(rows['up']['holm'],0.)
        self.assertTrue(rows['up']['passed'])
        self.assertFalse(rows['down']['passed'])
        self.assertFalse(rows['tie']['passed'])

    def test_two_series_insufficient(self):
        y = np.repeat([1.,1.,-.01,-.01],64)
        r = d.family({'two':y})['two']
        self.assertLess(r['holm'],.05)
        self.assertGreater(r['low'],0.)
        self.assertFalse(r['passed'])

    def test_closed_testing(self):
        rng = np.random.default_rng(128)
        rows = {str(i):rng.normal(i/8,1,80) for i in range(5)}
        actual = d.family(rows)
        expected = audit17.family({k:v.tolist() for k,v in rows.items()})
        audit17.check(actual,expected)
        for key,v in rows.items():
            self.assertAlmostEqual(stats.ttest_1samp(v,0).pvalue,actual[key]['p'])

    def test_reject_incomplete(self):
        for v in (np.ones(15),np.full(16,np.nan),np.zeros((16,1))):
            with self.assertRaises(AssertionError):
                d.family({'bad':v})


def synthetic():
    ids = np.array([(s,i) for s in range(171101,171105) for i in range(32)])
    rng = np.random.default_rng(42)
    raw = rng.random((128,3,2,4,4))
    law = rng.integers(0,2,(128,5))
    log = np.zeros((128,9,5,16))
    for i,(_,line) in enumerate(ids):
        n = 3+3*(line%2)
        log[i,:,0,0] = n
        fee = 1600*n*(n+6)+1360*(n+3)*(n+9)
        for stage,a,g in np.ndindex(3,2,4):
            paid = (12000+fee*(stage!=0)) if g==0 else 0
            k = n+3*a
            u = 1200*k*(k+6)
            steps = (810000-paid)//u
            raw[i,stage,a,g,2:] = [120000+paid+u*steps,steps]
        direct = int(rng.integers(2))
        trial = int(rng.integers(2))
        for mode,stage,a in [(6,0,direct),(1,1,trial),(0,2,trial)]:
            row = log[i,mode,0]
            row[1:4] = n+3*a,2 if stage else a,a
            row[4] = rng.integers(2)
            row[9:13] = raw[i,stage,a,0]
            row[13] = fee if stage else 0
            row[15] = row[4]*8000
            row[11] += row[15]-12000
    return dict(first=raw,law=law,seeds=ids,log=log)


class Ledger(unittest.TestCase):
    def unpack(self,data):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/'test.npz'
            np.savez(p,**data)
            return d.read(p)

    def test_matched_decomposition(self):
        _,_,_,before,after,raw = self.unpack(synthetic())
        curves,lines,_ = d.effects(raw,before,after)
        np.testing.assert_array_equal(curves['expense'],0)
        np.testing.assert_allclose(lines['carry'],lines['contrib_F']+lines['contrib_G'])
        np.testing.assert_allclose(lines['vs_direct'],lines['switch']+lines['trial']+lines['carry'])
        np.testing.assert_array_equal(curves['carry'][:,-1],lines['late'])

    def test_bad_rows(self):
        for k,pos in [('first',(36,1,0,1,2)),('first',(42,2,1,3,3)),('seeds',(6,0)),
                      ('log',(30,6,0,9)),('log',(33,0,0,12)),('log',(7,0,0,2)),
                      ('log',(50,1,0,3)),('log',(42,0,0,15)),('log',(124,2,0,0))]:
            data = synthetic()
            data[k][pos] += 1
            with self.subTest(field=k,pos=pos),self.assertRaises(AssertionError):
                self.unpack(data)

    def test_repeat_will_not_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)
            np.savez(src/'test.npz',**synthetic())
            with self.assertRaises(FileExistsError):
                d.run(src,src)

    def test_guard_late_not_average(self):
        y = np.zeros((8,3,2,4,4))
        y[...,1] = 1.
        act = np.zeros(8,int)
        y[:,2,:,3,1] = 1.05
        self.assertTrue(d.effects(y,act,act)[2]['passed'])
        y[:,2,:,3,1] = 1.051
        self.assertFalse(d.effects(y,act,act)[2]['passed'])

    def test_sign_and_selection(self):
        raw = np.zeros((4,3,2,4,4))
        raw[:,1,0,:,0] = 1.
        raw[:,1,1,:,0] = 2.
        chosen = np.array([0,1,0,0])
        _,g,_ = d.effects(raw,chosen,chosen)
        np.testing.assert_array_equal(g['carry'],[.8,1.6,.8,.8])
        self.assertAlmostEqual(g['contrib_F'].mean(),.6)
        self.assertAlmostEqual(g['contrib_G'].mean(),.4)

    def test_guard_direct(self):
        y = np.zeros((8,3,2,4,4))
        z = np.zeros(8,int)
        y[...,1] = 1.
        y[:,0,:,3,1] = .94
        self.assertFalse(d.effects(y,z,z)[2]['passed'])


class Archive(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root/'results'
        self.data = synthetic()
        np.savez(self.root/'test.npz',**self.data)
        self.silent_run()

    def silent_run(self):
        from contextlib import redirect_stdout
        import io
        with redirect_stdout(io.StringIO()):
            d.run(self.root,self.out)
            audit17.audit(self.root,self.out)

    def rejected(self):
        from contextlib import redirect_stdout
        import io
        with redirect_stdout(io.StringIO()),self.assertRaises(AssertionError):
            audit17.audit(self.root,self.out)

    def test_bad_alternate_budget(self):
        self.data['first'][120,1,1,3,2] += 1
        np.savez(self.root/'test.npz',**self.data)
        self.rejected()

    def test_changed_series(self):
        import json
        p = self.out/'summary.json'
        results = json.loads(p.read_text())
        results['main']['fixed_G']['series'][1] += .005
        p.write_text(json.dumps(results))
        self.rejected()

    def test_switched_group(self):
        p = self.out/'trajectory.csv'
        p.write_text(p.read_text().replace('chosen_F,','chosen_G,'))
        self.rejected()

    def test_changed_effects(self):
        p = self.out/'effects.npz'
        with np.load(p,allow_pickle=False) as z:
            fields = dict(z)
        fields['switch'][33,2] += .00001
        np.savez(p,**fields)
        self.rejected()

    def test_degenerate_action_groups(self):
        _,width,law,before,after,raw = d.read(self.root/'test.npz')
        after[:] = 1
        curves,_,_ = d.effects(raw,before,after)
        out = list(d.trajectory(curves,width,law,after))
        self.assertNotIn('chosen_F',{r['group'] for r in out})
        self.assertTrue(all(r['n']==128 for r in out if r['group']=='chosen_G'))


if __name__=='__main__':
    unittest.main()
