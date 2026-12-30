import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
import numpy as np
import route13 as r


def artificial():
    x = np.zeros((8,18))
    g = np.array([0]*4+[1]*4)
    d = np.array([1.,-.1,0.,1e-10, .15,.2,-.4,-.01])
    return x,g,d


def equal_budget():
    def block(row):
        return np.array(row)[None,None,:]
    z = dict(kind=block([1,1,1,1,1,1,0]),base=block([0]*7),
             candidate=block([1,1,1,2,1,0,1]),allowed=block([1,1,0,1,1,0,1]),
             cost=np.array([[[[10,12,12]]*7]]),decision=block([1,0,0,0,0,0,0])[...,None],
             mse=np.array([[[[.25,.25,.5]]*7]]))
    z['cost'][0,0,4,1]+=1
    z['mse'][0,0,0,1]=0.
    z['mse'][0,0,1,1]=.5
    return z


class Archive(TestCase):
    def test_hash_chain(self):
        r.verify_sources()

    def test_fit_risk_masks_and_caps(self):
        net = r.train(*artificial())
        self.assertEqual(net['sizes'][0].tolist(),[4,2,1,1])
        self.assertEqual(net['sizes'][1].tolist(),[4,4,2,2])
        np.testing.assert_allclose(net['table'][2],[.75,.5,.85/3,.51/3])
        self.assertAlmostEqual(net['table'][0,2],(.5+10*.85/3)/11)
        self.assertFalse(net['heads'].any())

    def test_seed_and_dimensions(self):
        x,g,y = artificial()
        x[:,0]=np.arange(len(x))
        model = r.train(x,g,y)
        self.assertEqual(model['hidden'].size+model['heads'].size,528)
        for k,v in r.train(x,g,y).items():
            np.testing.assert_array_equal(v,model[k])
        self.assertTrue(model['heads'].any())

    def test_empty_sign(self):
        x,g,y=artificial()
        with self.assertRaises(ValueError):
            r.train(x,g,abs(y))

    def test_empty_offer(self):
        result = r.predict({},0,0,False,3,0,0,[.1]*8)
        np.testing.assert_array_equal(result,np.zeros((2,4)))

    def test_direction_group_and_gate(self):
        net = r.train(*artificial())
        self.assertEqual(len(set(r.DIR[r.DIR>=0])),6)
        for flag in [False,True]:
            y,p = r.predict(net,0,1,flag,2,1,0,np.zeros(8))
            np.testing.assert_array_equal(p,net['table'][int(flag)])
            np.testing.assert_array_equal(y,p)

    def test_outcome_clips(self):
        net = r.train(*artificial())
        net['heads'][:]=[1000,-1000,1000,-1000]
        net['hidden'][:]=1.
        y,_ = r.predict(net,0,1,False,2,1,0,np.zeros(8))
        np.testing.assert_array_equal(y,[1.,0.,.5,0.])

    def test_exclude_non_pairs_and_allow_rejected(self):
        z = dict(kind=np.array([0,1,1,1]),base=np.zeros(4,int),
                 candidate=np.array([1,1,1,0]),allowed=np.array([1,0,1,0],bool),
                 ids=np.array([[[0,1,2],[0,2,3],[0,4,5]]]*4),cost=np.array([[1,2,3]]*4),
                 mse=np.array([[1.,2.,3.]]*4))
        for k in r.RISK:
            z[k]=np.zeros(4)
        x,g,y = r.archive_sample(z)
        self.assertEqual(x.shape,(2,18))
        np.testing.assert_array_equal(g,[0,1])
        np.testing.assert_array_equal(y,[1.,1.])
        np.testing.assert_array_equal(x[:,6:10],[[0,2,2,1],[1,2,2,1]])

    def test_training_not_inference(self):
        with self.assertRaises(ValueError):
            r.observe(None,np.zeros((64,4)),np.zeros((48,2)),None,None,None,0)

    def test_margin_and_fee(self):
        self.assertEqual(r.choose(0,1,0,1.,0.,0.,.00025),0)
        self.assertEqual(r.choose(0,1,0,1.,0.,0.,.000251),1)
        self.assertEqual(r.choose(0,1,1000,1.,0.,0.,.000251),0)
        self.assertEqual(r.choose(0,1,0,1.,.1,.5,.01),0)
        self.assertEqual(r.choose(0,1,0,1.,.1,.01,.01),1)

    def test_alternative_parity(self):
        net = r.train(*artificial())
        values = (np.ones((1,1)),np.ones(3,bool),np.array([0.,1.,0.]),np.ones(3),np.ones(3))
        with patch.object(r.seven,'forecast',return_value=values), patch.object(
                    r.old,'factors',return_value=np.zeros(8)):
            for idx,restricted in [(2,0),(3,2)]:
                plan = r.plans(None,None,np.arange(9).reshape(3,3),np.ones(3,int),net,idx)
                self.assertEqual(plan['width'],2)
                self.assertEqual(plan['single'],restricted)
                self.assertEqual(plan['single_allowed'],bool(restricted))


class Scores(TestCase):
    def test_conditional_permutation(self):
        e,ct = r.shuffle(equal_budget())
        np.testing.assert_array_equal(e.ravel(),[.125,.125,0,0,0,0,0])
        self.assertEqual(ct,dict(groups=1,members=2,different=1,effective=1))

    def test_constant_effect(self):
        data = equal_budget()
        data['mse'][0,0,:,1]=.75
        gain,_ = r.shuffle(data)
        self.assertAlmostEqual(gain.sum(),0.)

    def test_single_side(self):
        data = equal_budget()
        data['decision'][:]=0
        gain,ct = r.shuffle(data)
        self.assertFalse(gain.any())
        self.assertFalse(any(ct.values()))

    def test_severe_strict(self):
        row=r.counts(np.array([.1,.5,.0001,1e-10,-.01,-1e-10]))
        self.assertEqual(row['severe'],1)
        self.assertEqual(row['same'],2)
        self.assertEqual(row['worse'],3)
        self.assertEqual(row['better'],1)

    def test_all_trajectories(self):
        report=r.reporter(6)
        self.assertEqual(report(np.zeros(576))['p'],1.)
        with self.assertRaises(ValueError):
            report(np.zeros(575))
        self.assertEqual(report(np.ones(576))['p'],2/20001)
        self.assertAlmostEqual(report(np.eye(6,96))['mean'],1/96)

    def test_gates(self):
        rows = {k:dict(p=p,wins=w,ci95=[-1. if k==1 else 1.,2.])
                for k,(p,w) in enumerate(((.015,2),(.016,3),(.017,1),(.001,2)))}
        r.holm(rows)
        np.testing.assert_allclose([r['holm'] for r in rows.values()],[.045,.045,.045,.004])
        self.assertEqual([r['significant'] for r in rows.values()],[True,False,False,True])

    def test_archives_are_immutable(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/'test.npz'
            r.save(p,dict(x=np.arange(3)),False)
            r.save(p,dict(x=np.arange(3)),True)
            with self.assertRaises(FileExistsError):
                r.save(p,dict(x=np.arange(3)),False)
            with self.assertRaises(AssertionError):
                r.save(p,dict(x=np.arange(3,dtype=float)),True)
