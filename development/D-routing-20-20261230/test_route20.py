"""Synthetic tests for paid diagnostic selection and audit tamper checks."""
from contextlib import redirect_stdout
import io
import itertools
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import route20 as m


class MatchedTests(unittest.TestCase):
    def test_exact_randomization(self):
        cost = np.random.default_rng(99).uniform(.05,1.,(3,5,4))
        route = np.array([[0,1,1,2,0],[1,1,1,1,1],[0,2,0,2,3]])
        timing,assignment = m.matched(cost,route)
        for i,row in enumerate(route):
            choices = np.array(list(itertools.permutations(row)))
            keep = ((choices!=0)==(row!=0)).all(axis=1)
            outcomes = cost[i,np.arange(5),choices]
            actual = cost[i,np.arange(5),row]
            np.testing.assert_allclose(timing[i],outcomes.mean(0)-outcomes[keep].mean(0),atol=1.e-13)
            np.testing.assert_allclose(assignment[i],outcomes[keep].mean(0)-actual,atol=1.e-13)

    def test_single_diagnostic_type(self):
        timing,assign = m.matched(np.array([[[1.,0.],[1.,2.]]]),np.array([[1,0]]))
        np.testing.assert_array_equal(timing,[[.5,.5]])
        np.testing.assert_array_equal(assign,0.)

    def test_unconditional_purchase(self):
        timing,assign = m.matched(np.array([[[1.,0.,2.],[1.,2.,0.]]]),np.array([[1,2]]))
        np.testing.assert_array_equal(timing,0.)
        np.testing.assert_array_equal(assign,1.)

    def test_no_purchase(self):
        timing,assign = m.matched(np.array([[[1.,0.,2.],[1.,2.,0.]]]),np.array([[0,0]]))
        np.testing.assert_array_equal(timing,0.)
        np.testing.assert_array_equal(assign,0.)

    def test_fees_cancel_on_average(self):
        cost = np.random.default_rng(3).uniform(.05,1.,(6,5,3))
        route = np.random.default_rng(8).integers(3,size=(6,5))
        comparable = cost+np.array([.01,.04,.16])
        for a,b in zip(m.matched(cost,route),m.matched(comparable,route),strict=True):
            np.testing.assert_allclose(a.mean(1),b.mean(1),atol=1.e-14)

    def test_invalid_route(self):
        for bad in (-1,3,.5):
            self.assertRaises(AssertionError,m.matched,np.ones((1,1,3)),np.array([[bad]]))

    def test_tied_holm(self):
        items = dict()
        for i,p in enumerate([.002,.01,.01,.8]):
            items[i] = dict(p=p,series=[1.,1.,1.,1.],low=.01)
        self.assertFalse(m.adjust(items))
        self.assertEqual([x['holm'] for x in items.values()],[.008,.03,.03,.8])

    def test_no_variance(self):
        for x in [0.,1.,-1.]:
            val = m.paired(np.full(128,x),np.repeat(np.arange(4),32))
            self.assertEqual(val['p'],float(x==0))
            self.assertEqual(m.adjust({'a':val}),x>0)



def artificial(seed=201101,policy='good'):
    ids=np.array([(seed+s,i) for s in range(4) for i in range(32)])
    shape=(128,3,4)
    cause=(np.arange(3)[None,:,None]+np.zeros((128,1,1),int)+np.array([0,0,1,0]))%3
    width=3+3*(ids[:,1]%2)
    tariff=np.zeros((128,4,4))
    tariff[:,:,1:]=.003
    tariff[:,0,1:]=.2
    node=np.zeros(shape+(4,),int)
    prob=np.eye(3)[np.broadcast_to(np.array([0,0,1,2]),node.shape)].copy()
    prob[:,:,:,0]=1/3
    qa=np.broadcast_to(np.array([0,1,7,8]),node.shape).copy()
    loss=np.ones(shape+(9,))*.12
    loss[...,0]=.08
    for j,k in enumerate([1,7,8]):
        loss[...,k]=np.where(cause==j,.01+ids[:,None,None,1]/100000,.12)
    scores=np.take_along_axis(loss,qa,axis=3)+tariff[:,None]+.00025*(qa!=0)
    if policy=='skip':
        scores[...,0]=0
    if policy=='fixed':
        scores[...,1]=0
    chosen=scores.argmin(-1)
    route=np.stack([chosen,chosen*0],axis=-1)
    action=np.take_along_axis(qa,route,axis=-1)
    return dict(seeds=ids,cause=cause,width=width,modes=np.array(['full','blind']),tariff=tariff,
                route=route,action=action,qnode=node,qprob=prob,qaction=qa,loss=loss,scores=scores)


class Application(unittest.TestCase):
    def run_case(self,policy):
        with tempfile.TemporaryDirectory() as work,redirect_stdout(io.StringIO()):
            tree=Path(work)
            for name,base in m.SETS.items():
                np.savez(tree/(name+'.npz'),**artificial(base,policy))
            m.run(tree,tree/'out')
            result=json.loads((tree/'out'/'summary.json').read_text())
            return result

    def test_selective(self):
        out=self.run_case('good')
        self.assertTrue(out['passed'])
        self.assertTrue(out['test']['coverage'])
        self.assertEqual(out['test']['groups']['all']['paid']['events'],128*3*3)

    def test_all_skip(self):
        out=self.run_case('skip')
        self.assertFalse(out['passed'])
        self.assertEqual(out['test']['J']['full'],out['test']['J']['skip'])
        self.assertIsNone(out['confirm']['groups']['all']['paid_gain'])

    def test_all_fixed(self):
        out=self.run_case('fixed')
        self.assertFalse(out['passed'])
        self.assertEqual(out['test']['J']['full'],out['test']['J']['knockout'])
        self.assertEqual(out['test']['controls']['timing']['mean'],0.)

    def invalid(self,key,at,value):
        with tempfile.TemporaryDirectory() as work:
            path=Path(work)/'test.npz'
            d=artificial()
            d[key][at]=value
            np.savez(path,**d)
            self.assertRaises(AssertionError,m.extract,path,201101)

    def test_changed_price(self):
        self.invalid('tariff',(0,0,0),.02)

    def test_changed_repair(self):
        self.invalid('qaction',(0,0,0,3),1)

    def test_changed_distribution(self):
        self.invalid('qprob',(0,0,0,1),[.3,.3,.3])

    def test_changed_decision(self):
        self.invalid('route',(0,0,0,0),1)

    def test_invalid_node(self):
        self.invalid('qnode',(0,0,0,1),4)

    def test_mismatched_triplet(self):
        self.invalid('cause',(0,0,0),1)


class Independent(unittest.TestCase):
    def test_audit_and_tamper(self):
        import audit20
        with tempfile.TemporaryDirectory() as work,redirect_stdout(io.StringIO()):
            tree=Path(work)
            for name,base in m.SETS.items():
                np.savez(tree/(name+'.npz'),**artificial(base,'good'))
            m.run(tree,tree/'out')
            audit20.audit(tree,tree/'out')
            path=tree/'out'/'summary.json'
            out=json.loads(path.read_text())
            out['test']['groups']['all']['paid']['events']+=1
            path.write_text(json.dumps(out))
            self.assertRaises(AssertionError,audit20.audit,tree,tree/'out')

    def test_tariff_pressure(self):
        import csv
        import prices20
        with tempfile.TemporaryDirectory() as work:
            tree=Path(work)
            for name,base in m.SETS.items():
                np.savez(tree/(name+'.npz'),**artificial(base,'good'))
            output=io.StringIO()
            prices20.evaluate(tree,output)
            records=list(csv.DictReader(io.StringIO(output.getvalue())))
            self.assertEqual(len(records),16)
            for name in m.SETS:
                rows={float(r['scale']):r for r in records if r['group']==name}
                self.assertEqual(int(rows[0]['skip']),0)
                self.assertEqual(int(rows[1]['skip']),384)
                self.assertEqual(float(rows[1]['gain_vs_keep_routes']),0.)

    def test_consistent_physical_signals(self):
        import replay20
        start=np.zeros(230)
        start[0]=1.
        start[21]=.5
        initial=np.array([.5,0.,0.,0.,1.,0.])
        gain=.4
        clean=np.tanh(.55*.5+.71*.55)
        lost=np.tanh(.5)*.5*gain
        drift=np.array([np.arctanh(clean+lost)-np.arctanh(clean),0.])
        signals,cost=replay20.case(start,3,initial,np.tile(initial,(32,1)),drift,gain,0)
        np.testing.assert_allclose(signals[:,0],lost)
        baseline=(clean-np.tanh(.5)*.5)**2/2
        np.testing.assert_allclose([cost[0,1],cost[1,7],cost[2,8]],baseline)
        np.testing.assert_allclose(cost[:,2],cost[:,0])
        self.assertRaises(AssertionError,replay20.case,start,3,initial,np.tile(initial,(32,1)),
                          -drift,gain,0)


if __name__=='__main__':
    unittest.main()
