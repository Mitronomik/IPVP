"""Synthetic-only tests for command accounting, localization, and inference."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy import stats

import audit20 as audit
import depth20 as b


class Statistics(unittest.TestCase):
    def test_constant_contrasts(self):
        rows = b.family(dict(pos=np.ones(128),neg=-np.ones(128),null=np.zeros(128)))
        self.assertTrue(rows['pos']['passed'])
        self.assertFalse(rows['neg']['passed'])
        self.assertEqual(rows['null']['p'],1.)
        self.assertEqual(rows['null']['low'],0.)
        self.assertEqual(rows['pos']['holm'],0.)
        self.assertEqual(rows['neg']['holm'],0.)

    def test_three_positive_series(self):
        two = np.repeat([10.,10.,0.,0.],32)
        three = np.repeat([10.,10.,10.,-1.],32)
        s = b.family(dict(two=two,three=three))
        self.assertLess(s['two']['holm'],.05)
        self.assertFalse(s['two']['passed'])
        self.assertTrue(s['three']['passed'])

    def test_closed_testing(self):
        rng = np.random.default_rng(77)
        raw = {str(k):rng.normal(size=128)+k/10. for k in range(5)}
        audit.check(b.family(raw),audit.family({k:a.tolist() for k,a in raw.items()}))

    def test_direct_t(self):
        y = np.arange(128)-60
        got = b.family(dict(y=y))['y']
        self.assertAlmostEqual(got['p'],stats.ttest_1samp(y,0).pvalue)
        self.assertEqual(got['holm'],got['p'])
        self.assertEqual(got['positive'],67)

    def test_disallow_nan_and_sizes(self):
        for v in (np.full(128,np.nan),np.ones(127),np.ones((128,4)),np.ones(0)):
            with self.assertRaises(AssertionError):
                b.family(dict(a=v))

def fixture(seed=201101):
    ids = np.array([(s,i) for s in range(seed,seed+4) for i in range(32)])
    width = 3+3*(ids[:,1]%2)
    cause = np.broadcast_to((np.arange(3)[None,:,None]+[0,0,1,2])%3,b.SHAPE).copy()
    tgt = np.tile([0,1,2,0],(128,1))
    prices = np.tile([0.,.0004,.0005,.0006],(128,4,1))
    loss = np.ones((*b.SHAPE,9))
    effect = np.zeros((*b.SHAPE,6,2))
    for k in range(3):
        q = (tgt[:,None,:]==k)&(cause==0)
        effect[...,k,0] = q
        loss[...,k+1] = 1-q
    for k in [1,2]:
        loss[...,6+k] = 1-(cause==k).astype(int)
    dnode = np.zeros((*b.SHAPE,3),int)
    dnode[...,0] = tgt[:,None,:]
    dnode[...,2] = (dnode[...,0]+1)%3
    dprob = np.repeat(np.eye(3)[cause][...,None,:],3,axis=-2)
    daction = b.act(dprob,dnode)
    qprob = np.full((*b.SHAPE,4,3),1/3.)
    qprob[...,1,:] = dprob[...,0,:]
    qnode = np.zeros((*b.SHAPE,4),int)
    qnode[...,1] = dnode[...,0]
    qaction = b.act(qprob,qnode)
    modes = np.array(['stale','blind','shuffle','nomap','nohistory','full'])
    prob = np.full((*b.SHAPE,len(modes),3),1/3.)
    node = np.zeros((*b.SHAPE,len(modes)),int)
    route = np.ones_like(node)
    route[...,1] = 0
    for j,k in enumerate([5,3,2]):
        prob[...,k,:] = dprob[...,j,:]
        node[...,k] = dnode[...,j]
    scores = np.tile([1.,0.,1.,1.],(*b.SHAPE,1))
    return dict(seeds=ids,width=width,cause=cause,target=tgt,tariff=prices,loss=loss,effect=effect,
                modes=modes,route=route,prob=prob,node=node,action=b.act(prob,node),
                qprob=qprob,qnode=qnode,qaction=qaction,dprob=dprob,dnode=dnode,
                daction=daction,scores=scores)


class Functional(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.src = self.root/'test.npz'
        self.d = fixture()

    def load(self):
        np.savez(self.src,**self.d)
        return b.read(self.src,201101)

    def test_decision_boundary(self):
        p = np.array([[.6,.2,.2],[.4,.4,.2],[.1,.61,.29],[.1,.3,.6]])
        np.testing.assert_array_equal(b.act(p,np.ones(4,int)),[2,0,7,8])

    def test_balanced_causes(self):
        self.d['cause'][0,0,0] = 1
        with self.assertRaises(AssertionError):
            self.load()

    def test_invalid_pad(self):
        self.d['effect'][0,0,0,4] = 1
        with self.assertRaises(AssertionError):
            self.load()

    def test_target_outside_width(self):
        self.d['target'][0,0] = 3
        with self.assertRaises(AssertionError):
            self.load()

    def test_illegal_action(self):
        self.d['daction'][0,0,0,0] = 0
        with self.assertRaises(AssertionError):
            self.load()

    def test_check_purchased_fork(self):
        self.d['qprob'][0,0,0,1] = [.9,.1,0.]
        with self.assertRaises(AssertionError):
            self.load()

    def test_bad_tariff(self):
        self.d['tariff'][0,0,0] = .00001
        with self.assertRaises(AssertionError):
            self.load()

    def test_balanced_denominators(self):
        f,line = b.effects(self.load())
        result = b.summarize(f,line)
        self.assertTrue(result['practical'])
        s = result['groups']['all']
        for k,r in [('events',1536),('self',512),('other',1024),('norm_correct',512)]:
            self.assertEqual(s[k],r)
        self.assertEqual(s['modes']['full']['applied_correct'],512)
        self.assertEqual(s['modes']['nomap']['applied_correct'],256)
        self.assertAlmostEqual(s['chance'],.25)
        self.assertAlmostEqual(s['modes']['full']['J'],.00065)
        np.testing.assert_allclose(line['gain_nomap'],2/12)
        np.testing.assert_allclose(line['localize_nomap'],.5)
        np.testing.assert_allclose(line['vs_decline'],1.-.00065)

    def test_localization_independent_of_acceptance(self):
        d = self.load()
        d['action'][...,0] = 0
        d['prob'][...,0,:] = 1./3
        f,line = b.effects(d)
        s = b.summarize(f,line)
        self.assertFalse(s['practical'])
        row = s['groups']['all']['modes']['full']
        self.assertEqual(row['applied_correct'],0)
        self.assertEqual(row['proposed_correct'],512)

    def test_voluntary_missing(self):
        f,line = b.effects(self.load())
        f['natural'][:] = False
        s = b.summarize(f,line)
        self.assertFalse(s['coverage'])
        self.assertFalse(s['practical'])
        self.assertIsNone(s['groups']['voluntary']['modes']['full']['J'])

    def test_apply_wrongly_to_healthy_nodes(self):
        f,line = b.effects(self.load())
        f['action'][:,1,0,0] = 1
        self.assertFalse(b.summarize(f,line)['safe'])

    def test_tied_healthy_controls(self):
        d = self.load()
        d['prob'][...,2,:] = d['prob'][...,0,:]
        d['node'][...,2] = d['node'][...,0]
        d['action'][...,2] = d['action'][...,0]
        f,line = b.effects(d)
        s = b.summarize(f,line)
        self.assertFalse(s['primary'])
        self.assertEqual(s['main']['gain_shuffle']['holm'],1.)

    def test_cli_and_holdout(self):
        for key,first in b.SOURCES.items():
            np.savez(self.root/(key+'.npz'),**fixture(first))
        out = self.root/'out'
        b.run(self.root,out)
        audit.audit(self.root,out)
        self.assertTrue(json.loads((out/'summary.json').read_text())['passed'])
        with self.assertRaises(FileExistsError):
            b.run(self.root,out)


import controls20 as ctrl


class ControlChecks(unittest.TestCase):
    def test_strictly_collinear(self):
        r = np.array([3.,4.])
        c = np.array([[4.,-3.],[6.,8.],[-3.,-4.],[0.,0.]])
        np.testing.assert_allclose(ctrl.residuals(r,c),[1.,0.,0.,1.])

    def test_zero_signal(self):
        v = ctrl.residuals(np.zeros(2),np.eye(2))
        np.testing.assert_array_equal(v,np.ones(2))

    def test_declines_honored(self):
        old = np.array([0,2,7,8,1,6])
        np.testing.assert_array_equal(ctrl.replace(old,np.zeros_like(old)),[0,1,7,8,1,1])

    def test_same_fees(self):
        old = np.arange(9)
        new = ctrl.replace(old,np.zeros_like(old))
        loss = np.ones((9,9))
        np.testing.assert_array_equal(ctrl.loss_for(loss,old,.005),ctrl.loss_for(loss,new,.005))

    def test_silence_copies(self):
        rng = np.random.default_rng(99)
        for n in (3,6):
            w = ctrl.unpack(np.r_[rng.normal(size=n*n+7*n+2),np.zeros(230-(n*n+7*n+2))],n)
            x = rng.normal(size=(4,4))
            gain = np.ones(n)
            gain[0] = .42
            hidden = np.tanh(x @ w[0].T+w[3])
            expected = (hidden.mean(axis=0)*gain)[:,None]*w[2].T
            np.testing.assert_allclose(ctrl.effects(w,x,gain),expected,rtol=0.,atol=1.e-14)
            actual = ctrl.effects(w,x,np.ones(n))-ctrl.effects(w,x,gain)
            np.testing.assert_allclose(actual[1:],0.,rtol=0.,atol=1.e-14)

    def test_read_only(self):
        old = np.array([2,4,0,8])
        new = ctrl.replace(old,np.ones(4,int))
        new[0] = 4
        np.testing.assert_array_equal(old,[2,4,0,8])

    def test_synthetic_mechanism(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            d = fixture()
            n = d['width']
            rng = np.random.default_rng(9)
            base = rng.normal(0,.3,(128,230))
            diag = rng.normal(size=(128,4,4,4))
            noise = np.zeros((128,4,6,2))
            weak = np.full((128,4),.6)
            contrib = np.zeros_like(noise)
            alarm = np.zeros((128,4,2))
            for i,size in enumerate(n):
                base[i,size*size+7*size+2:] = 0.
                A,B,C,bias,c = ctrl.unpack(base[i],size)
                h = np.tanh(diag[i] @ A.T+bias)
                for t in range(4):
                    j = d['target'][i,t]
                    contrib[i,t,:size] = h[t,0,:,None]*C.T
                    alarm[i,t] = .6*contrib[i,t,j]
                    sel = np.nonzero(d['cause'][i,:,t]==0)[0].item()
                    d['effect'][i,sel,t,j] = -.6*h[t,:,j].mean()*C[:,j]
            d.update(contrib=contrib,alarm=alarm,rule=d['daction'][...,1])
            np.savez(root/'test.npz',**d)
            np.savez(root/'test-raw.npz',start=base,diag=diag,noise=noise,loss_gain=weak)
            out = root/'out'
            out.mkdir()
            check = ctrl.one(root,out,'test')
            for k in ('from_C','from_contrib'):
                self.assertEqual(check[k]['all']['correct'],512)
            self.assertEqual(check['events']['q2_angle']['correct'],512)

if __name__=='__main__':
    unittest.main()
