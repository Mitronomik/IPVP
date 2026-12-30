"""Synthetic tests for the temporal analysis and its independent audit."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import time19 as task
import audit19 as audit
import diagnostic19 as diag
import replay_moves19 as replay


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
        x = np.random.default_rng(19).normal(size=(3,len(g)))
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


def fixture(base):
    ids = np.array([(j,k) for j in range(base,base+4) for k in range(32)])
    turn = np.tile([0,2,2,0],(128,1))
    turn[1::2] = [3,3,2,2]
    first = dict(seeds=ids,motor=turn,law=np.tile([0,0,1,1],(128,1)))
    start = np.zeros((128,4,4,2))
    truth = np.zeros((128,4,6,4,4,5,2))
    truth[...,0] = np.arange(5)
    forecast = truth.copy()
    for k in (1,2,3,4,5):
        forecast[:,:,k] = np.roll(truth[:,:,k],1,axis=-2)
    same = np.column_stack((np.ones(128,bool),turn[:,1:]==turn[:,:-1]))
    forecast[:,:,2][same] = truth[:,:,2][same]
    action = forecast[...,0].argmin(-1)
    return first,dict(names=np.array(task.MODES),goal=start,start=start,velocity=start,
                      forecast=forecast,truth=truth,action=action)


def randomized(base):
    rng = np.random.default_rng(base)
    d,v = fixture(base)
    for k in ('start','velocity','goal','forecast','truth'):
        v[k] = rng.normal(size=v[k].shape)
    v['truth'][:,:,:,:,0] = v['truth'][:,:,:1,:,0]
    for k in ('forecast','truth'):
        v[k][:,0,2] = v[k][:,0,0]
    v['action'] = np.square(v['forecast']-v['goal'][:,:,None,:,None,None,:]).sum(-1).argmin(-1)
    return d,v


class Cohorts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root/'out'

    def save(self,d,v,name='test'):
        np.savez(self.root/(name+'.npz'),**d)
        np.savez(self.root/(name+'-moves.npz'),**v)

    def unpack(self,d,v):
        self.save(d,v)
        return task.extract(self.root,'test',191101)

    def test_paired(self):
        data = self.unpack(*fixture(191101))
        summary,arrays = task.analyze(**data)
        self.assertTrue(summary['practical'])
        self.assertEqual(summary['changed'],192)
        self.assertEqual(summary['stale_same'],0.)
        np.testing.assert_array_equal(arrays['gain'][:,:6],1.)
        np.testing.assert_array_equal(arrays['gain'][:,6:],4.)

    def test_interaction_requires_change_specificity(self):
        d,v = fixture(191101)
        for k in ('forecast','action'):
            v[k][:,1:,2] = v[k][:,1:,1]
        summary,_ = task.analyze(**self.unpack(d,v))
        self.assertFalse(summary['primary'])
        self.assertFalse(summary['main']['interaction']['passed'])
        self.assertTrue(summary['main']['stale_change']['passed'])

    def test_forecast_uses_only_first(self):
        d,v = fixture(191101)
        before = self.unpack(d,v)
        v['forecast'][:,:,4,:,1:] += 10.
        after = self.unpack(d,v)
        np.testing.assert_array_equal(before['forecast'],after['forecast'])

    def test_reject_bad_choice(self):
        d,v = fixture(191101)
        v['action'][2,3,2,2,2] = 4
        with self.assertRaises(AssertionError):
            self.unpack(d,v)

    def test_reject_broken_pair(self):
        d,v = fixture(191101)
        v['truth'][0,3,1,1,0,2,1] += .2
        with self.assertRaises(AssertionError):
            self.unpack(d,v)

    def test_reject_leakage_to_first_decision(self):
        d,v = fixture(191101)
        v['forecast'][0,0,2,0,1,4,0] += .01
        with self.assertRaises(AssertionError):
            self.unpack(d,v)

    def test_identical_forecasts_break_ties_by_first_index(self):
        d,v = fixture(191101)
        v['forecast'][:] = 0.
        v['action'][:] = 0
        summary,_ = task.analyze(**self.unpack(d,v))
        self.assertFalse(summary['primary'])
        self.assertEqual(summary['main']['interaction']['p'],1.)
        v['action'][0,0,0,0,0] = 1
        with self.assertRaises(AssertionError):
            self.unpack(d,v)

    def test_bad_line(self):
        d,v = fixture(191101)
        for pattern in ([0,0,0,0],[1,2,3,2],[0,0,0,4]):
            d['motor'][0] = pattern
            with self.assertRaises(AssertionError):
                self.unpack(d,v)

    def test_reject_duplicate_and_missing(self):
        d,v = fixture(191101)
        v['names'][0] = 'blank'
        with self.assertRaises(AssertionError):
            self.unpack(d,v)

    def test_missing_and_nan(self):
        d,v = fixture(191101)
        d['seeds'][0] = d['seeds'][1]
        with self.assertRaises(AssertionError):
            self.unpack(d,v)
        d,v = fixture(191101)
        v['start'][0,0,0,0] = np.nan
        with self.assertRaises(AssertionError):
            self.unpack(d,v)

    def test_coverage_threshold(self):
        data = self.unpack(*fixture(191101))
        data['different'][11:,:,1] = 0
        self.assertFalse(task.analyze(**data)[0]['primary'])
        data['different'][11,2,1] = 1
        self.assertTrue(task.analyze(**data)[0]['primary'])

    def test_permutation_of_modes(self):
        d,v = fixture(191101)
        for k in ('forecast','truth','action'):
            v[k] = v[k][:,:,::-1]
        v['names'] = v['names'][::-1]
        self.assertTrue(task.analyze(**self.unpack(d,v))[0]['primary'])

    def test_export(self):
        import csv
        self.save(*fixture(191101))
        self.save(*randomized(191201),name='confirm')
        with contextlib.redirect_stdout(io.StringIO()):
            task.run(self.root,self.out)
            diag.run(self.root,self.out,self.root/'extra')
        with (self.root/'extra'/'cases.csv').open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows),1024)
        self.assertEqual(rows[1]['stale_actions'],'1111|1111|1111|1111')
        self.assertEqual(rows[2]['stale_actions'],'0000|0000|0000|0000')
        self.assertEqual(rows[3]['motor_changed'],'1')
        self.assertEqual(rows[0]['motor_changed'],'')

    def test_end_to_end_and_tamper(self):
        self.save(*fixture(191101))
        self.save(*randomized(191201),name='confirm')
        with contextlib.redirect_stdout(io.StringIO()):
            task.run(self.root,self.out)
            audit.verify(self.root,self.out)
            with self.assertRaises(FileExistsError):
                task.run(self.root,self.out)
            path = self.out/'summary.json'
            d = json.loads(path.read_text())
            self.assertFalse(d['passed'])
            d['test']['coverage']['blank'] = 1
            path.write_text(json.dumps(d))
            with self.assertRaises(AssertionError):
                audit.verify(self.root,self.out)


class Replay(unittest.TestCase):
    def test_quarter_turn(self):
        x = np.array([[3.,4.],[-1.,2.]])
        np.testing.assert_array_equal(replay.rotate(x,1),[[-4.,3.],[-2.,-1.]])
        for angle in range(4):
            np.testing.assert_array_equal(replay.rotate(replay.rotate(x,angle),-angle),x)

    def test_first_predictions_and_goal(self):
        rng = np.random.default_rng(99)
        def arr(*shape):
            return rng.normal(size=shape)*.2
        n = 3
        net = replay.unpack(arr(n*n+7*n+2),n)
        enc = dict(a=arr(12,8),b=arr(8),into=arr(8,8),out=arr(8,8),
                   self=arr(8,8),bias=arr(8))
        emb = replay.graph(net,rng,1,1,enc)
        self.assertEqual(emb.shape,(8,))
        w = dict(a=arr(32,32),b=arr(32),c=arr(32,2),d=arr(2))
        obs = arr(12,6)
        start,velocity,goal = arr(3,4,2)
        def act(mode,g):
            return replay.forward(net,obs,emb,w,mode,start,velocity,g,1,1)
        p,y,choices = act('full',goal)
        self.assertEqual(p.shape,(4,4,5,2))
        self.assertEqual(y.shape,p.shape)
        self.assertEqual(choices.shape,(4,4))
        np.testing.assert_array_equal(p[:,0],act('full',-goal)[0][:,0])
        for mode in ('blank','shuffled','nod0','nograph'):
            pred,truth,_ = act(mode,goal)
            np.testing.assert_array_equal(y[:,0],truth[:,0])
            self.assertTrue(np.any(pred[:,0]!=p[:,0]))

    def test_shuffle_retains_observed_displacements(self):
        obs = np.random.default_rng(19).normal(size=(12,6))
        v = replay.code(obs,False)
        w = replay.code(obs,True)
        np.testing.assert_array_equal(v[4:],w[4:])
        self.assertTrue(np.any(v[:4]!=w[:4]))


if __name__=='__main__':
    unittest.main()
