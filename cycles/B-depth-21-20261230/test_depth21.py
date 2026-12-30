from pathlib import Path
import json
import unittest
import numpy as np
import depth21 as m
import audit21 as audit

ROOT = Path(__file__).resolve().parent/'results'
eq = np.testing.assert_array_equal


class Decision(unittest.TestCase):
    def test_cost(self):
        y = np.array([[.2,.1,12000.,0.],[.6,.5,780000.,4.]])
        self.assertAlmostEqual(m.cost0(y),.8*.4+.2*.3+396000.*5e-10)

    def test_matched_material(self):
        eq(m.margins(np.array([1.,.6,.3,.2,.1])).round(5),[.4,.7,.4,.2])

    def test_ties(self):
        self.assertEqual(m.decide([.0,.01,0,0],6),0)

    def test_penalty(self):
        self.assertEqual(m.decide([.002,.009,.001,.001],6),3)
        self.assertEqual(m.decide([.002,.019,.001,.001],6),4)

    def test_growth_disabled(self):
        for p in ([0.,.04,1.,2.],[.02,.04,3.,0.]):
            self.assertEqual(m.decide(p,9),2)
            self.assertEqual(m.decide(p,3,False),2)

    def test_choice_utility(self):
        self.assertEqual(m.decide([-.05,-.04,.04,.06],6),4)
        self.assertEqual(m.decide([-.05,-.04,.03,.01],6),0)

    def test_cut_forbidden_inputs(self):
        a,b = np.arange(7.),np.arange(12.)
        f = m.feature(a,b,b,np.ones(1),np.ones(8))
        a[-2:] = 9999.
        eq(f,m.feature(a,b,b,np.ones(1),np.ones(8)))


class Evidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = audit.read(ROOT/'training.npz')
        cls.data = audit.panel(ROOT,213101)
        cls.summary = json.loads((ROOT/'summary.json').read_text())['test']

    def test_graph_ablated(self):
        w = {k[8:]:v for k,v in self.train.items() if k.startswith('nograph_')}
        x = self.train['x'][:10].copy()
        a = m.predict(x,w,False)
        x[:,-8:] += 40
        eq(a,m.predict(x,w,False))

    def test_growth_ineligible_labels(self):
        t = self.train
        eq(np.isnan(t['y'][:,2]),t['x'][:,0]==.75)
        eq(np.isnan(t['y'][:,3]),t['x'][:,0]==.75)

    def test_no_counterfactual(self):
        d = self.data
        x = {k:v for k,v in d.items() if k not in ('book','ledger','law','motor','seeds','ends')}
        w = {k[5:]:v for k,v in self.train.items() if k.startswith('full_')}
        audit.close(m.predict(x['x'],w,True),x['forecast'][...,0,:])

    def test_no_future_archive(self):
        d = self.data
        self.assertTrue((d['archive']<np.arange(4)[None,:,None]).all())
        eq(d['archive'][:,:,4:],-1)

    def test_persistent_width(self):
        d = self.data
        eq(np.diff(d['width'],axis=1),3*(d['action'][:,:-1]>=3))
        self.assertLessEqual(d['width'].max(),9)

    def test_forge_archive(self):
        d = self.data
        forged = d['archive'].copy()
        forged[0,0,0] = 0
        with self.assertRaises(AssertionError):
            audit.check_run(dict(d,archive=forged),self.train)

    def test_forge_spend(self):
        d = self.data
        ledger = d['ledger'].copy()
        ledger[0,0,0,0,2] += 1
        with self.assertRaises(AssertionError):
            audit.check_spend(ledger,d['action'],d['width'])

    def test_forge_effect(self):
        d = self.data
        book = d['book'].copy()
        book[0,0,3,0,0] += .2
        with self.assertRaises(AssertionError):
            audit.check_effects(dict(d,book=book),self.train,self.summary)

    def test_forge_verdict(self):
        with self.assertRaises(AssertionError):
            audit.check_effects(self.data,self.train,dict(self.summary,primary=not self.summary['primary']))


if __name__=='__main__':
    unittest.main()
