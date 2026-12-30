"""Synthetic tests for the temporal analysis and its independent audit."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import time18 as task
import audit18 as audit
import diagnostic18 as diag
import memory18 as mem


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
        x = np.random.default_rng(18).normal(size=(3,len(g)))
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


def simulate(n,r,a,fixed=False):
    m = n+3*a
    bills = []
    probe = {3:180000,6:367920,9:0}[n] if r==2 else 0
    ctrl = 0 if fixed else 12000
    for h in range(4):
        extra = 0 if h else ctrl+probe
        unit = 1200*m*(m+6)
        steps = (810000-extra)//unit
        bills.append([.1+.01*a,.08,steps*unit+extra,steps])
    return [r,a,n,m,0,probe,ctrl,0.,0.,0.],bills


def fixture(seed):
    ids = np.array([(s,i) for s in range(seed,seed+4) for i in range(32)])
    modes = np.array(task.MODES)
    log = np.zeros((128,6,4,10))
    ledger = np.zeros((128,6,4,4,4))
    local = np.zeros((128,4,2,4,4))
    aim = np.zeros((128,4,2,2),int)
    panel = np.zeros((128,4,2,2,4,4))
    valid = np.zeros((128,4),bool)
    for i,(_,no) in enumerate(ids):
        for j in range(6):
            n,seen = 3+3*(no%2),False
            for pos in range(4):
                probe = j<4 and no%3 and pos in (0,2) and n<9
                a = int(n<9 and ((pos==2 and j in (2,3)) or
                                  (pos==1 and j==1) or (probe and no%4==1)))
                r = 2 if probe else a
                log[i,j,pos],ledger[i,j,pos] = simulate(n,r,a,j==5)
                if j==0:
                    for paid in range(2 if n<9 else 1):
                        for grow in range(2 if n<9 else 1):
                            panel[i,pos,paid,grow] = simulate(n,2 if paid else grow,grow)[1]
                if j==0 and seen:
                    valid[i,pos] = True
                    aim[i,pos,0] = r,a
                    local[i,pos,0] = ledger[i,j,pos]
                    b = 1-a if n<9 else 0
                    aim[i,pos,1] = b,b
                    local[i,pos,1] = simulate(n,b,b)[1]
                seen = seen or probe
                n += 3*a
    return dict(seeds=ids,modes=modes,log=log,ledger=ledger,local_action=aim,
                panel=panel,local=local,local_valid=valid,law=np.zeros((128,4),int))


class Cohorts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = fixture(181101)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root/'out'

    def unpack(self,**changes):
        path = self.root/'test.npz'
        np.savez(path,**{**self.raw,**changes})
        return task.extract(path,181101)

    def test_age(self):
        d = self.unpack()
        np.testing.assert_array_equal(d['age'][0],[0,0,0,0])
        np.testing.assert_array_equal(d['age'][1],[0,1,2,3])
        np.testing.assert_array_equal(d['age'][2],[0,1,2,1])
        summary,arrays = task.analyze(**d)
        self.assertTrue(summary['coverage'])
        self.assertGreater(summary['opportunity']['capped']['lines'],0)
        np.testing.assert_array_equal(arrays['gain'][0,3],0.)
        np.testing.assert_array_equal(arrays['paired'][:,3],arrays['gain'][:,3].sum(1)/4)

    def test_duplicate_line(self):
        ids = self.raw['seeds'].copy()
        ids[1] = ids[0]
        with self.assertRaises(AssertionError):
            self.unpack(seeds=ids)

    def test_missing_and_nan(self):
        x = self.raw['ledger'].copy()
        with self.assertRaises(AssertionError):
            self.unpack(ledger=x[:127])
        x[0,1,1,1,0] = np.nan
        with self.assertRaises(AssertionError):
            self.unpack(ledger=x)

    def test_altered_ledger(self):
        for key,index in [('ledger',(0,1,2,0,2)),('ledger',(0,3,1,1,3)),
                          ('log',(1,0,0,5)),('log',(0,5,0,6)),
                          ('local',(2,1,1,0,2)),('local',(2,1,0,1,0)),
                          ('local',(0,0,1,2,1)),('local_action',(0,1,1,0)),
                          ('log',(1,0,2,2)),('ledger',(2,2,1,0,0))]:
            x = self.raw[key].copy()
            x[index] += 1
            with self.subTest(key=key,index=index),self.assertRaises(AssertionError):
                self.unpack(**{key:x})

    def test_invalid_fork(self):
        for i,j in [(0,0),(2,1),(1,3)]:
            valid = self.raw['local_valid'].copy()
            valid[i,j] = not valid[i,j]
            with self.assertRaises(AssertionError):
                self.unpack(local_valid=valid)

    def test_all_ties(self):
        d = self.unpack()
        d['aim'][:,:,1] = d['aim'][:,:,0]
        d['local'][:,:,1] = d['local'][:,:,0]
        summary,out = task.analyze(**d)
        self.assertFalse(summary['coverage'])
        self.assertFalse(summary['primary'])
        self.assertEqual(summary['main']['mask']['p'],1.)
        np.testing.assert_array_equal(out['paired'][:,3],0.)

    def test_no_trial(self):
        x = {k:v[np.zeros(128,int)] for k,v in self.raw.items() if k not in ('modes','seeds')}
        d = self.unpack(**x)
        summary,_ = task.analyze(**d)
        self.assertFalse(summary['coverage'])
        self.assertEqual(summary['opportunity']['valid']['lines'],0)

    def test_secondary_failure(self):
        d = self.unpack()
        d['ledger'][:,4:,:,:,:2] += .2
        summary,_ = task.analyze(**d)
        self.assertTrue(summary['practical'])
        d['ledger'][:,5,3,3,1] = 0.
        summary,_ = task.analyze(**d)
        self.assertTrue(summary['primary'])
        self.assertFalse(summary['guard'])
        self.assertFalse(summary['practical'])

    def test_independent_panel(self):
        d = self.raw.copy()
        d['panel'] = d['panel'].copy()
        d['panel'][2,1,0,1,0,0] += .1
        with self.assertRaises(AssertionError):
            audit.inspect(d,181101)

    def test_export(self):
        import csv
        self.unpack()
        np.savez(self.root/'confirm.npz',**fixture(181201))
        dest = self.root/'csv'
        with contextlib.redirect_stdout(io.StringIO()):
            task.run(self.root,self.out)
            diag.run(self.root,self.out,dest)
        with (dest/'cases.csv').open() as f:
            entries = list(csv.DictReader(f))
        self.assertEqual(len(entries),1024)
        self.assertEqual(entries[0]['mask_loss'],'')
        self.assertEqual(float(entries[0]['mask_gain']),0.)
        self.assertEqual(entries[7]['age'],'3')
        self.assertEqual(entries[7]['eligible'],'0')
        data = json.loads((dest/'diagnostic.json').read_text())
        self.assertEqual(sum(data['test']['first_trial']),128)

    def test_replay_and_tamper(self):
        self.unpack()
        repeat = fixture(181201)
        np.savez(self.root/'confirm.npz',**repeat)
        with contextlib.redirect_stdout(io.StringIO()):
            task.run(self.root,self.out)
            audit.verify(self.root,self.out)
            with self.assertRaises(FileExistsError):
                task.run(self.root,self.out)
            path = self.out/'summary.json'
            d = json.loads(path.read_text())
            d['confirm']['main']['mask']['p'] = 1.
            path.write_text(json.dumps(d))
            with self.assertRaises(AssertionError):
                audit.verify(self.root,self.out)


class Memory(unittest.TestCase):
    def test_mask_and_shuffle(self):
        matrix = np.arange(48,dtype=float).reshape(3,16)
        matrix[:,9] = [1.,1.,0.]
        events = matrix.copy()
        slots,masked = mem.memory(events,'mask')
        np.testing.assert_array_equal(masked[:,:11],events[:,:11])
        np.testing.assert_array_equal(masked[[0,2]],events[[0,2]])
        np.testing.assert_array_equal(masked[1,11:],0.)
        np.testing.assert_array_equal(events,matrix)
        slots,shuffled = mem.memory(events,'shuffle')
        np.testing.assert_array_equal(shuffled[:,:11],events[:,:11])
        np.testing.assert_array_equal(shuffled[:,11:],events[[2,0,1],11:])
        np.testing.assert_array_equal(events,matrix)
        slots,latest = mem.memory(events,'recent')
        self.assertEqual(slots,[2])
        np.testing.assert_array_equal(latest,events[-1:])
        self.assertEqual(mem.memory(events,'blank')[0],[])

    def test_signal_replay(self):
        z = np.zeros
        w = dict(q=z((7,8)),k=z((16,4)),v=z((16,4)),g=z((16,1)),a=z((15,1)),b=z(1),
                 c=z((1,3)),d=np.array([0.,0.,1.]))
        post = dict(a=z((14,1)),b=z(1),c=z((1,2)),d=np.array([1.,0.]))
        x,log = z((1,4,4,7)),z((1,4,4,10))
        log[...,0] = 2.
        log[...,2:4] = 3.
        labels = np.array(['full','blank','shuffle','recent'])
        data = dict(log=log,modes=labels,scores=z((1,4,4,3)),panel_act=z((1,4)),
                    local_action=z((1,4,2,2)),local_valid=np.array([[False,True,True,True]]))
        data['local_action'][:,1:,:,0] = 2.
        data['scores'][...,2] = .01
        sig = dict(context=x,trial=z((1,4,4,5)),feedback=z((1,4,4,4)),reward=z((1,4,4)),
                   event=z((1,4,4,16)),attention=z((1,4,4,2,4)),after=z((1,4,4,2)))
        sig['event'][...,[9,15]] = 1.
        sig['after'][...,0] = .01
        for j,label in enumerate(labels):
            for d in range(4):
                indices = [] if label=='blank' else list(range(d))
                if label=='recent':
                    indices = indices[-1:]
                sig['attention'][0,j,d][:,indices+[3]] = 1./(1+len(indices))
        check = mem.inspect(data,sig,w,post)
        self.assertEqual(check['masked']['choices'],3)
        self.assertEqual(check['masked']['terminal_recalculated'],3)
        self.assertEqual(check['masked']['changed'],0)
        data['local_action'][0,2,1,1] = 1
        with self.assertRaises(AssertionError):
            mem.inspect(data,sig,w,post)


if __name__=='__main__':
    unittest.main()
