"""Synthetic tests for the temporal analysis and its independent audit."""
import unittest
import numpy as np
import time17 as task
import audit17 as audit


class Decisions(unittest.TestCase):
    def contrast(self,x):
        return task.paired(np.array(x),np.arange(len(x))%4)

    def test_constant_tie(self):
        r = self.contrast([0.]*8)
        self.assertEqual((r['low'],r['high'],r['p']),(0.,0.,1.))
        self.assertFalse(task.holm({'same':r}))

    def test_nonzero_constant(self):
        rows = {k:self.contrast([v]*8) for k,v in [('a',3.),('b',-2.)]}
        self.assertFalse(task.holm(rows))
        self.assertTrue(rows['a']['passed'])
        self.assertFalse(rows['b']['passed'])
        self.assertEqual(rows['a']['positive'],8)
        self.assertEqual(rows['b']['negative'],8)

    def test_malformed(self):
        for x in [np.ones((4,2)),np.arange(3),[np.inf,0,1,2]]:
            with self.assertRaises(AssertionError):
                self.contrast(x)

    def test_series_gate(self):
        r = self.contrast([1.,1.,0.,0.]*100)
        self.assertFalse(task.holm({'r':r}))
        self.assertGreater(r['low'],0.)
        self.assertLess(r['holm'],.05)

    def test_adjustment(self):
        rows = {k:dict(p=p,low=.001,series=[1.,1.,1.,0.])
                for k,p in zip('abcd',[.018,.5,.011,.012])}
        self.assertFalse(task.holm(rows))
        self.assertEqual(rows['a']['holm'],.044)
        self.assertEqual(rows['b']['holm'],.5)
        self.assertTrue(rows['d']['passed'])

    def test_border(self):
        r = dict(p=.05,low=.001,series=[1.,1.,1.,0.])
        self.assertTrue(task.holm({'z':r}))
        r['low'] = 0.
        self.assertFalse(task.holm({'z':r}))

    def test_paired_calculation(self):
        g = np.arange(64)%4
        x = np.random.default_rng(17).normal(size=(3,len(g)))
        rows = {str(i):task.paired(v,g) for i,v in enumerate(x)}
        manual = {str(i):audit.contrast(v,g) for i,v in enumerate(x)}
        self.assertEqual(task.holm(rows),audit.adjust(manual))
        audit.compare(manual,rows)

    def test_audit_checks_shape_and_types(self):
        for value in [False,1.,[1],1]:
            with self.assertRaises(AssertionError):
                audit.compare(0,value)
        with self.assertRaises(AssertionError):
            audit.compare({'v':1},{'v':1,'x':0})


def fixture():
    ids = np.array([(s,i) for s in range(171101,171105) for i in range(32)])
    gap = np.tile([0,4,1,1,4],(128,1))
    law = np.tile([0,1,1,0,0],(128,1))
    log = np.zeros((128,5,5,16))
    log[...,5:7] = -1
    for i,(_,no) in enumerate(ids):
        n = 3+3*(no%2)
        unit = 1200*n*(n+6)
        for j in range(5):
            archive = j in (0,2,3)
            for k,g in enumerate(gap[i]):
                t = k==0 and j<3
                write = archive and k<4
                key = 0 if k and archive else -1
                value = 1 if k>=2 and j==2 else key
                memory = 8000*write+4000*(key>=0)
                trial = (1360*(n*(n+6)+(n+3)*(n+9))+240*n*(n+6))*t
                steps = (810000-trial-12000*archive)//unit
                paid = memory+trial+steps*unit+120000+g*unit
                log[i,j,k] = [n,n,2*t,0,write,key,value,0,0,.01*k,.1,paid,steps,trial,g*unit,memory]
    return ids,law,gap,log


class Cohort(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = fixture()

    def test_cells(self):
        d = task.organize(*self.data)
        np.testing.assert_array_equal(d['slot'][0],[2,3,4,1])
        np.testing.assert_array_equal(d['law'][0],[1,0,0,1])
        summary,paired = task.report(**d)
        self.assertEqual(paired['gain'].shape,(128,2,4))
        self.assertEqual(summary['coverage']['long_shuffle'],0)
        self.assertFalse(summary['primary'])
        self.assertFalse(summary['practical'])
        self.assertEqual(summary['panels']['long_change']['shuffle']['displaced'],0)

    def test_duplicate_cell(self):
        ids,law,gap,log = self.data
        altered = gap.copy()
        altered[0,1] = 1
        with self.assertRaises(AssertionError):
            task.organize(ids,law,altered,log)

    def test_first_outcome_excluded(self):
        ids,law,gap,log = self.data
        alt = log.copy()
        alt[:,0,0,9] += 10.
        expected = task.organize(*self.data)
        actual = task.organize(ids,law,gap,alt)
        np.testing.assert_array_equal(actual['loss'],expected['loss'])

    def test_tampering(self):
        ids,law,gap,log = self.data
        for mode,step,col,v in [(0,2,5,4),(2,2,6,0),(0,0,6,0),(0,1,2,1),
                                (1,0,4,1),(0,4,4,1),(4,1,2,2),(0,2,1,0)]:
            altered = log.copy()
            altered[0,mode,step,col] = v
            with self.assertRaises(AssertionError):
                task.organize(ids,law,gap,altered)

    def test_bills(self):
        ids,law,gap,log = self.data
        for k in range(11,16):
            altered = log.copy()
            altered[0,0,0,k] += 1
            with self.assertRaises(AssertionError):
                task.organize(ids,law,gap,altered)

    def test_missing_and_nan(self):
        ids,law,gap,log = self.data
        with self.assertRaises(AssertionError):
            task.organize(ids,law,gap,log[:127])
        bad = log.copy()
        bad[0,0,2,9] = np.nan
        with self.assertRaises(AssertionError):
            task.organize(ids,law,gap,bad)

    def test_transition_averaging(self):
        d = task.organize(*self.data)
        d['loss'][:] = 0
        d['loss'][:,0,1:] = 1
        d['loss'][:,3,1:] = 2
        report,out = task.report(**d)
        np.testing.assert_array_equal(out['gain'][:,0,:],.5)
        np.testing.assert_array_equal(out['gain'][:,1,:],1.)
        self.assertTrue(all(x['passed'] for x in report['main'].values()))
        self.assertFalse(report['primary'])  # No action changes


def synthetic(path):
    ids,law,gap,log = fixture()
    raw = np.zeros((128,9,5,16))
    raw[:,[0,2,3,6,7]] = log
    np.savez_compressed(path,seeds=ids,law=law,gap=gap,log=raw,scores=np.zeros((128,9,5,3)))


class EndToEnd(unittest.TestCase):
    def test_synthetic_archive(self):
        import json
        from pathlib import Path
        import tempfile
        import contextlib
        import io
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            out = root/'out'
            synthetic(root/'test.npz')
            with contextlib.redirect_stdout(io.StringIO()):
                task.run(root,out)
                audit.verify(root,out)
                with self.assertRaises(FileExistsError):
                    task.run(root,out)
                summary = out/'summary.json'
                d = json.loads(summary.read_text())
                d['primary'] = True
                summary.write_text(json.dumps(d))
                with self.assertRaises(AssertionError):
                    audit.verify(root,out)

    def test_wrong_address(self):
        rows = fixture()[-1][0,2].copy()
        pauses = [0,4,1,1,4]
        scores = np.zeros((5,3))
        audit.verify_path(rows,pauses,3,'shuffle',scores)
        rows[3,6] = 2.
        with self.assertRaises(AssertionError):
            audit.verify_path(rows,pauses,3,'shuffle',scores)


if __name__=='__main__':
    unittest.main()
