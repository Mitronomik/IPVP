from pathlib import Path
import unittest
import numpy as np
import life23 as a
from audit23 import read
from sensitivity23 import report,decompose
import json

ROOT = Path(__file__).parent/'results'


class GateTests(unittest.TestCase):
    def test_select_and_budget(self):
        def choose(mode,t):
            return a.choose(mode,np.zeros((2,5)),t,np.array([15,16]),np.ones(2,int),
                            np.array([4,3]),np.array([.002,.003]),
                            np.array([[.2,.3,.1],[.6,.6,.6]]),.1,.002)
        np.testing.assert_array_equal(choose('full',7),[4,1])
        np.testing.assert_array_equal(choose('seed3',7),[1,1])
        np.testing.assert_array_equal(choose('rare',8),[4,1])
        np.testing.assert_array_equal(choose('rare',7),[1,1])
        np.testing.assert_array_equal(choose('calibrated',8),[1,1])

    def test_exhaustion_in_diagnostic(self):
        p = dict(ticks=np.zeros(10),tokens=np.zeros(10,int),history=np.zeros((10,12,7)),base=np.zeros((10,35)))
        m = read(ROOT/'models.npz')
        nets = [{k[3:]:v for k,v in m.items() if k.startswith(f'm{i}_')} for i in range(3)]
        self.assertFalse(a.intervention(p,nets,-2,1)['buy'].any())
        p['tokens'][:] = 1
        self.assertTrue(a.intervention(p,nets,-2,1)['buy'].all())
        p['tokens'][-1] = 0
        with self.assertRaises(AssertionError):
            a.intervention(p,nets,-2,1)

    def test_clock_eligibility(self):
        for lag in (5,6):
            days = np.arange(29,41)
            paid = (np.arange(48)%3==0)&(np.arange(48)<(days+lag)[:,None])
            expected = [] if lag==5 else [40]
            self.assertEqual(days[paid.sum(1)==16].tolist(),expected)

    def test_short_long(self):
        h = np.zeros((1,12,7))
        h[0,0,2] = 1
        q = a.features(np.zeros((1,35)),h)
        self.assertEqual(q.shape,(1,56))
        self.assertEqual(q.sum(),1/12)
        h[0,-1,2] = 1
        self.assertAlmostEqual(a.features(np.zeros((1,35)),h).sum(),1+1/3+2/12)

    def test_adapted_full_replay(self):
        # Grant two rows identical prior history and change only current hidden fields.
        # The present decision must remain identical regardless of that change.
        d = read(ROOT/'test.npz')
        inputs = {k:np.repeat(d[k][:1,0],2,axis=0) for k in ('alarm','sigma','loc','cue','loss','diag','proposal')}
        inputs['width'] = np.repeat(d['width'][0],2)
        for k in ('loss','diag','proposal'):
            inputs[k][1,18:] = 0
        inputs['alarm'][1,19:] = 0.
        m = read(ROOT/'models.npz')
        nets = [{k[3:]:v for k,v in m.items() if k.startswith(f'm{i}_')} for i in range(3)]
        class Fixture:
            prior = staticmethod(lambda old,alarm,sigma,loc,width,cue,active,trace:
                                 (np.c_[np.zeros((2,15)),trace],np.zeros((2,5))))
            encode = staticmethod(lambda x,s,t,spent:np.c_[x,np.zeros((2,8))])
            predict = staticmethod(lambda w,x:np.ones((2,3,5)))
            gather = staticmethod(lambda s,q:s[np.arange(2),q])
            @staticmethod
            def step(d,i,t,q,a,z):
                z = z.copy()
                z[:,0] += d['loss'][:,t,0]
                return a,z,np.zeros(2)
        from unittest.mock import patch
        with patch.multiple(a,A=Fixture,OLD=None,FROZEN=[0]*3,create=True):
            r = a.play(inputs,'full',nets)
        for k in ('route','value'):
            np.testing.assert_array_equal(r[k][0,:19],r[k][1,:19])

    def test_history_supplies_no_unpaid_diagnostic(self):
        base = np.zeros((2,35))
        h = np.zeros((2,12,7))
        h[0,-1,0] = 1
        h[1,-1,0] = 1
        h[1,-1,1] = 1
        self.assertNotEqual(a.features(base,h)[0].sum(),a.features(base,h)[1].sum())
        np.testing.assert_array_equal(*a.features(base,np.zeros_like(h)))

    def test_substitutions(self):
        self.assertEqual(report(ROOT),json.loads((ROOT.parent/'sensitivity.json').read_text()))
        np.testing.assert_allclose(decompose(np.array([[0,1,0,1,0,1,0,1]])),[[1,0,0]])
        np.testing.assert_allclose(decompose(np.array([[0,0,0,0,0,0,0,1]])),np.ones((1,3))/3)

    def test_both_paired_inputs(self):
        for panel in ('test','confirm'):
            d = read(ROOT/(panel+'.npz'))
            for i,j in [(8,9),(4,5)]:
                m = np.arange(48)<=d['switch'][:,None]
                np.testing.assert_array_equal(d['route'][:,i][m],d['route'][:,j][m])
            np.testing.assert_array_equal(d['route'][:,2],d['route'][:,3])


if __name__=='__main__':
    unittest.main()
