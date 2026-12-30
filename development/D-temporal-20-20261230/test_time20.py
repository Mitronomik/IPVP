"""Synthetic tests for the temporal analysis and its independent audit."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import time20 as task
import audit20 as audit
import diagnostic20 as diag
import replay_memory20 as mem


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
    rng = np.random.default_rng(base)
    mode = np.array(['stale','blind','full','nohistory'])
    width = np.tile([3,6],64)
    ids = np.array([(j,k) for j in range(base,base+4) for k in range(32)])
    repeat = np.array([0]*12+[1]*10+[2]*10)
    path = np.tile(repeat,4)
    state = np.column_stack((np.zeros((128,2),int),np.ones(128,int),path))
    origin = (state[:,None,:]+np.arange(3)[None,:,None])%3
    shape = origin.shape
    route = np.repeat(rng.integers(0,4,size=(*shape,1)),4,axis=-1)
    fee = rng.uniform(.0,.001,size=(128,4,4))
    fee[...,0] = 0
    loss = rng.uniform(.006,.009,size=(*shape,9))
    loss[...,0] = .005
    np.put_along_axis(loss,np.where(origin==0,1,origin+6)[...,None],0.,axis=-1)
    guess = np.repeat(origin[...,None],4,axis=3)
    guess[:,:,:,3] = rng.integers(0,3,size=shape)
    node = np.zeros_like(guess)
    pred = np.eye(3)[guess]*.85+.05
    pred[:,:,1:,0] = pred[:,:,:-1,2]
    action = np.where(pred.argmax(-1)==0,node+1,pred.argmax(-1)+6)
    return dict(seeds=ids,cause=origin,width=width,modes=mode,route=route,loss=loss,tariff=fee,
                node=node,prob=pred,action=action)


def randomized(base):
    d = fixture(base)
    rng = np.random.default_rng(base+514)
    scores = rng.exponential(size=d['prob'].shape)
    d['prob'] = scores/scores.sum(-1,keepdims=True)
    d['node'] = np.floor(rng.random(d['action'].shape)*d['width'][:,None,None,None]).astype(int)
    for k in ('prob','node'):
        a = d[k]
        a[:,:,0,0] = a[:,:,0,2]
        a[:,:,1:,0] = a[:,:,:-1,2]
    g = d['prob'].argmax(-1)
    d['action'] = np.where(d['prob'].max(-1)<.6,0,np.where(g==0,d['node']+1,g+6))
    return d


class Cohorts(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.out = self.root/'out'
        self.d = fixture(201101)

    def inputs(self):
        p = self.root/'test.npz'
        np.savez(p,**self.d)
        return task.extract(p,201101)

    def test_matched_histories(self):
        r,raw = task.analyze(self.inputs())
        self.assertTrue(r['primary'])
        self.assertEqual(r['main']['switch_acc']['mean'],1.)
        self.assertEqual(r['main']['return_acc']['mean'],1.)
        self.assertEqual(r['main']['interaction_acc']['mean'],1.)
        self.assertEqual(raw['contrast_return_acc'].shape,(48,))
        self.assertEqual(r['profile']['keep']['events'],120)
        self.assertEqual(r['profile']['third']['events'],120)
        self.assertEqual(r['profile']['return']['events'],144)
        self.assertEqual(r['profile']['repeat']['events'],384)
        self.assertAlmostEqual(r['unshifted_J']['switch']+.00025,r['controls']['switch_margin']['mean'])

    def test_all_phases(self):
        for k,seed in task.SETS.items():
            np.savez(self.root/(k+'.npz'),**randomized(seed))
        with contextlib.redirect_stdout(io.StringIO()):
            task.run(self.root,self.out)
        s = json.loads((self.out/'summary.json').read_text())
        self.assertEqual(s['passed'],s['test']['practical'] and s['confirm']['practical'])
        with self.assertRaises(FileExistsError):
            task.run(self.root,self.out)

    def test_bad_ids(self):
        self.d['seeds'] = self.d['seeds'][::-1]
        with self.assertRaises(AssertionError):
            self.inputs()

    def test_bad_family(self):
        self.d['cause'][0,:,3] = self.d['cause'][0,:,2]
        with self.assertRaises(AssertionError):
            self.inputs()

    def test_bad_twin(self):
        self.d['cause'][0,1,1] = self.d['cause'][0,0,1]
        with self.assertRaises(AssertionError):
            self.inputs()

    def test_stale_must_shift(self):
        self.d['prob'][0,0,2,0] = self.d['prob'][0,0,2,2]
        with self.assertRaises(AssertionError):
            self.inputs()

    def test_route_agreement(self):
        self.d['route'][0,0,3,3] = (self.d['route'][0,0,3,3]+1)%4
        with self.assertRaises(AssertionError):
            self.inputs()

    def test_node_out_of_range(self):
        self.d['node'][0,0,3,3] = 4
        with self.assertRaises(AssertionError):
            self.inputs()

    def test_posterior_normalization(self):
        self.d['prob'][0,0,1,3] *= .99
        with self.assertRaises(AssertionError):
            self.inputs()

    def test_wrong_threshold(self):
        self.d['action'][0,0,3,3] = 0
        with self.assertRaises(AssertionError):
            self.inputs()

    def test_on_threshold(self):
        self.d['prob'][0,0,3,3] = [.6,.3,.1]
        self.d['action'][0,0,3,3] = 1
        self.assertEqual(self.inputs()['action'][0,0,3,2],1)

    def test_tie_decline(self):
        self.d['prob'][0,0,3,3] = [.45,.45,.10]
        self.d['action'][0,0,3,3] = 0
        d = self.inputs()
        self.assertEqual(d['guess'][0,0,3,2],0)
        self.assertEqual(d['action'][0,0,3,2],0)
        self.assertEqual(d['J'][0,0,3,2],d['mse'][0,0,3,2]+d['fee'][0,0,3])

    def test_policies_order(self):
        original = self.inputs()
        for k in ('modes','action','route','prob','node'):
            self.d[k] = np.flip(self.d[k],axis=-2 if k=='prob' else -1)
        for k,a in self.inputs().items():
            np.testing.assert_array_equal(a,original[k])

    def test_zero_effect_not_history(self):
        for k in ('node','prob','action'):
            self.d[k][:,:,:,3] = self.d[k][:,:,:,2]
        table,_ = task.analyze(self.inputs())
        self.assertTrue(table['primary'])
        self.assertFalse(table['practical'])
        self.assertEqual(table['coverage']['history_repeat'],0)
        self.assertTrue(table['controls']['switch_margin']['passed'])
        self.assertTrue(table['controls']['return_margin']['passed'])
        self.assertEqual(table['unshifted_J']['returning'],0.)

    def test_audit_and_tamper(self):
        for k,seed in task.SETS.items():
            np.savez(self.root/(k+'.npz'),**randomized(seed))
        with contextlib.redirect_stdout(io.StringIO()):
            task.run(self.root,self.out)
            audit.verify(self.root,self.out)
        p = self.out/'paired.npz'
        with np.load(p,allow_pickle=False) as data:
            arrays = {k:data[k] for k in data.files}
        arrays['test_contrast_switch_J'][0] += .001
        np.savez(p,**arrays)
        with self.assertRaises(AssertionError):
            audit.verify(self.root,self.out)


    def test_diagnostics(self):
        for k,seed in task.SETS.items():
            np.savez(self.root/(k+'.npz'),**fixture(seed),target=np.zeros((128,4),int))
        with contextlib.redirect_stdout(io.StringIO()):
            task.run(self.root,self.out)
        diag.export(self.root,self.out,self.root)
        self.assertEqual(len((self.root/'cases.csv').read_text().splitlines()),3073)
        info = json.loads((self.root/'diagnostic.json').read_text())['test']
        self.assertEqual(info['switch']['all']['correct'][:2],[384,0])
        self.assertEqual(info['return']['all']['previous_type'][:2],[0,144])
        self.assertEqual(info['switch']['motor']['exact_repair'][:2],[128,0])
        self.assertIsNone(info['first']['all']['previous_type'])
        for stage in info.values():
            self.assertEqual(stage['all']['events'],sum(stage[k]['events'] for k in ('self','motor','world')))
            self.assertEqual(stage['all']['events'],sum(stage[k]['events'] for k in ('q0','q1','q2','q3')))

    def test_empty_subset(self):
        missing = np.zeros(3,bool)
        self.assertEqual(diag.describe(missing,None,None,None,None,None,None),dict(events=0))



class Replay(unittest.TestCase):
    def setUp(self):
        r = np.random.default_rng(42)
        self.alarm = np.array([[.2,-.1],[.04,.05]])
        self.width = np.array([3,6])
        self.noise = np.ones((2,3))*.014
        self.x = mem.context(self.alarm,self.noise,self.width,r.normal(size=(2,3)))
        self.y = r.normal(size=(2,3,3,2))
        self.ef = r.normal(size=(2,3,6,2))
        self.w = {}
        for prefix,n in {'value':9,'nohistory0':9,'full0':9,'full1':13,'full2':11,'full3':11}.items():
            for k,shape in zip('abce',[(n,16),16,(16,3),3]):
                self.w[prefix+'_'+k] = r.normal(size=shape)*.2

    def test_without_history(self):
        prediction = mem.diagnosis(self.w,self.x,self.alarm,0,self.y,self.ef,True)
        mem.check(prediction[:,1],prediction[:,0])
        np.testing.assert_allclose(prediction.sum(-1),1)
        full = mem.diagnosis(self.w,self.x,self.alarm,0,self.y,self.ef)
        self.assertFalse(np.array_equal(full[:,0],full[:,1]))

    def test_no_cross_probe(self):
        for q in range(4):
            expected = mem.diagnosis(self.w,self.x,self.alarm,q,self.y,self.ef)
            y = np.zeros_like(self.y)
            if q>0:
                y[...,q-1,:] = self.y[...,q-1,:]
            ef = self.ef if q==1 else np.zeros_like(self.ef)
            actual = mem.diagnosis(self.w,self.x,self.alarm,q,y,ef)
            np.testing.assert_array_equal(actual,expected)

    def test_delay_sign(self):
        initial = np.zeros((2,6))
        initial[:,4] = 1.
        labels = np.tile([0,1,2],(2,1))
        drift = np.arctanh(np.tanh(.71*.55)+.1)-.71*.55
        response,proj = mem.delayed(initial,np.tile([drift,0.],(2,1)),np.zeros((2,2)),labels,self.alarm)
        np.testing.assert_allclose(response[:,0],0.)
        np.testing.assert_allclose(response[:,1,0],-.1)
        self.assertTrue((response[:,2,0]>0).all())
        self.assertTrue((proj[:,1]<0).all() and (proj[:,2]>0).all())

    def test_first_is_blind(self):
        x = mem.context(self.alarm,self.noise,self.width,None)
        score,selected = mem.acquire(self.w,x,np.ones((2,4))*.01)
        mem.check(score[:,0],score[:,1])
        mem.check(score[:,0],score[:,2])
        np.testing.assert_array_equal(selected[:,0],selected[:,1])


if __name__=='__main__':
    unittest.main()
