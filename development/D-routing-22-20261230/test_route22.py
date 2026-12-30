"""Synthetic tests for the D-routing-22 cost and resource analysis."""
from itertools import product
import json
import unittest
import numpy as np
from route22 import MODES, SETS, analyze, bound, validate, timing, paired, adjust


def dummy():
    n,w,t = 128,4,48
    shape = n,w,t
    seeds = [(s,i) for s in range(221101,221105) for i in range(32)]
    cause = np.full(shape,-1,int)
    cause[:,0] = 0
    cause[:,2,-1] = 2
    loss = np.zeros(shape+(9,))
    loss[:90,2,-1,:8] = .005
    proposal = np.full(shape+(5,),-1,int)
    proposal[:,2,-1,2] = 8
    proposal[:,0,0,2] = 2
    proposal[:,0,3,1] = 1
    route = np.zeros(shape+(len(MODES),),int)
    route[:,:,::3,5] = 2
    route[:,:,::3,6] = 3
    route[:,2:,-1,0] = 2
    route[:,0,0,0] = 2
    route[:,0,3,0] = 1
    action = np.zeros_like(route)
    action[:,2,-1,0] = 8
    action[:,0,:3,0] = 2
    action[:,0,3:,0] = 1
    action[:,0,:,5] = 2
    J = .0006*(route>=2)+.00025*(np.diff(action,axis=2,prepend=0)!=0)
    J[:90,2,-1,1:] += .005
    return dict(seeds=np.array(seeds),width=np.full(n,3),modes=np.array(MODES),
                alarm=np.zeros(shape+(2,)),sigma=np.zeros(shape+(3,)),cue=np.zeros(shape,int),
                cause=cause,loss=loss,proposal=proposal,route=route,action=action,J=J)


class TestAnalysis(unittest.TestCase):
    def test_synthetic(self):
        report,v = analyze(dummy(),SETS['test'])
        json.dumps(report,allow_nan=False)
        self.assertFalse(report['primary'])
        self.assertFalse(report['practical'])
        for stat in report['controls'].values():
            self.assertEqual(stat['passed'],stat['mean']>0)
        self.assertEqual(report['common'],90)
        self.assertEqual(report['terminal']['full']['joint'],90)
        self.assertEqual(report['terminal']['full']['attempt'],128)
        self.assertEqual(report['terminal']['threshold']['joint'],0)
        self.assertEqual(report['timing']['clock']['mean_interval'],3.)
        self.assertEqual(report['timing']['full']['mean_interval'],None)
        np.testing.assert_array_equal(v['remaining'][:,0,1:],15)
        np.testing.assert_allclose(v['lower'][:90,2],.00085/48)
        np.testing.assert_allclose(v['lower'][90:,2],0.)
        np.testing.assert_allclose(v['dp_gap'][:,3].sum(1),.0006)

    def test_independent_audit(self):
        from audit22 import check
        d = dummy()
        s,v = analyze(d,SETS['test'])
        check(d,v,s)
        v['dp_gap'][0,0,-1] += .0001
        with self.assertRaises(AssertionError):
            check(d,v,s)

    def test_validation(self):
        for key,pos,value in [
            ('route',(0,0,0,0),1), ('route',(0,0,slice(1,18),0),3),
            ('route',(0,3,-1,0),4), ('route',(0,0,1,6),3),
            ('action',(0,0,1,0),0), ('J',(0,0,1,0),.00025),
            ('loss',(0,1,-1,8),.001), ('alarm',(0,2,-1,1),.1),
            ('proposal',(0,0,3,1),6), ('seeds',(0,0),0)]:
            with self.subTest(key=key,pos=pos):
                d = dummy()
                d[key][pos] = value
                with self.assertRaises(AssertionError):
                    validate(d,SETS['test'])

    def test_intervals(self):
        q = np.zeros((3,48),int)
        q[0,[0,3,8]] = 2
        q[1,10:26] = 4
        r = timing(q,(q>=2).cumsum(-1))
        self.assertEqual(r['n'],19)
        self.assertEqual(r['spent'],1)
        self.assertEqual(r['untouched'],1)
        self.assertEqual(r['mean_interval'],23/17)
        self.assertEqual(r['median_final_or_T'],48.)

    def test_dp_enumeration(self):
        # Waiting for the last opportunity is better than an early, short gain.
        loss = .001*np.array([[1.,0.,4.],[1.,1.,2.],[5.,7.,0.],[8.,9.,0.]])
        offer = np.array([[-1,-1,1,-1,-1],[-1,1,-1,-1,-1],
                          [-1,-1,-1,2,-1],[-1,-1,-1,-1,-1]])
        q = (2,1,0,0)
        def walk(path):
            a,cost,paid = 0,0.,0
            for t,k in enumerate(path):
                old = a
                if offer[t,k]>=0:
                    a = offer[t,k]
                paid += k>=2
                cost += loss[t,a]+.0006*(k>=2)+.00025*(a!=old)
            return cost,paid

        for limit in (1,2):
            paths = [p for p in product(range(5),repeat=4) if p[0]!=1 and walk(p)[1]<=limit]
            best = min(walk(p)[0] for p in paths)
            result = bound(*[np.asarray(x)[None,None] for x in
                             (loss,offer,q,[0,1,1,1],[limit]+[limit-1]*3)],limit)
            self.assertAlmostEqual(result['lower'].item()*4,best)
            self.assertAlmostEqual(result['dp_gap'].sum(),walk(q)[0]-best)
            self.assertGreater(result['immediate'][0,0,0],0.)
            if limit==1:
                self.assertLess(result['extended'][0,0,0],0.)
                self.assertAlmostEqual(result['last_token'][0,0,1],0.)

    def test_holm_series(self):
        series = np.repeat(np.arange(4),32)
        rows = {str(i):paired(x,series) for i,x in enumerate(
            [np.zeros(128),np.ones(128),np.where(series<2,10.,-1.),-np.ones(128)])}
        self.assertFalse(adjust(rows))
        self.assertEqual([x['passed'] for x in rows.values()],[False,True,False,False])
        self.assertEqual(rows['0']['holm'],1.)
        self.assertEqual(rows['1']['holm'],0.)
        self.assertLess(rows['2']['holm'],.05)


if __name__=='__main__':
    unittest.main()
