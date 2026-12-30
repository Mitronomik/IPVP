"""Synthetic panels for D-routing-19, including capped and missing trials."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import audit19
import route19


def artificial(seed,purchase=True):
    ids=np.array([(seed+s,i) for s in range(4) for i in range(32)])
    modes=np.array(['full','commit','direct','fixed','charged'])
    log=np.zeros((128,5,4,10))
    predictions=np.zeros((128,4,1,3,2))
    predictions[...,0]=-.01
    predictions[...,1]=[-.03,-.01,-.02]
    if purchase:
        predictions[:,1,0,:,1]=[.08,.12,.1]
    scores=np.zeros((128,4,1,3))
    scores[...,1:]=predictions.mean(3)-.5*predictions.std(3)
    panel=np.zeros((128,4,2,2,4,4))
    reset=np.zeros((128,4,2,4,4))
    post=np.full((128,4),-1)
    ledger=np.zeros((128,5,4,4,4))

    def block(n,pay,action,err,reserve=12000):
        result=[]
        for h in range(4):
            lump=0 if h else reserve+(0 if not pay else {3:180000,6:367920}[n])
            unit={3:32400,6:86400,9:162000}[n+3*action]
            steps=(810000-lump)//unit
            result.append([err,err,steps*unit+lump,steps])
        return result

    for i in range(128):
        for m in range(5):
            n=3+3*(i%2)
            for d in range(4):
                eligible=n<9
                pay=purchase and eligible and d==1 and m<2
                act=int(pay and m==0)
                fee={3:180000,6:367920}[n] if pay else 0
                ctrl=0 if m==3 else 12000
                log[i,m,d]=[2*int(pay),act,n,n+3*act,0,fee,ctrl,0.,0.,0.]
                if m==0 and eligible:
                    post[i,d]=int(d==1)
                for q in range(2 if eligible else 1):
                    for a in range(2 if eligible else 1):
                        error=1.+q*.01-q*a*(.1+.0002*i)
                        record=block(n,q,a,error,ctrl)
                        if m==0:
                            panel[i,d,q,a]=record
                            if q:
                                reset[i,d,a]=block(n,q,a,1.02)
                        if q==pay and a==act:
                            ledger[i,m,d]=record
                n+=3*act
    return dict(seeds=ids,modes=modes,log=log,scores=scores,panel=panel,
                panel_act=post,ledger=ledger,reset=reset,predictions=predictions,
                variants=np.array(['full']))


class RouteTests(unittest.TestCase):
    def whole(self,purchase):
        with tempfile.TemporaryDirectory() as work,redirect_stdout(io.StringIO()):
            tree=Path(work)
            np.savez(tree/'test.npz',**artificial(191101,purchase))
            np.savez(tree/'confirm.npz',**artificial(191201,purchase))
            route19.run(tree,tree/'out')
            audit19.audit(tree,tree/'out')
            result=json.loads((tree/'out'/'summary.json').read_text())
            self.assertEqual(result['passed'],purchase)
            s=result['test']
            s['counts']['paid']['events']+=1
            (tree/'out'/'summary.json').write_text(json.dumps(result))
            self.assertRaises(AssertionError,audit19.audit,tree,tree/'out')
            return s

    def test_synthetic_success_and_independent_audit(self):
        s=self.whole(True)
        self.assertEqual(s['counts']['capped']['events'],128)
        self.assertEqual(s['counts']['changed']['events'],128)
        self.assertEqual(s['buy']['all']['direct']['precision'],1.)
        self.assertEqual(s['buy']['all']['direct']['recall'],1.)
        self.assertAlmostEqual(s['main']['purchase']['mean'],
             sum(s['composition'][k] for k in ('price','held_inheritance','revision')))

    def test_no_paid_trials(self):
        s=self.whole(False)
        self.assertFalse(s['coverage'])
        self.assertIsNone(s['buy']['all']['direct']['precision'])
        self.assertIsNone(s['composition']['average_revision_if_changed'])
        self.assertEqual(s['main']['revision']['p'],1.)

    def test_fixed_timing_margin(self):
        mask=np.array([[True,True,True,False],[False]*4])
        paid=np.array([[True,False,True,False],[False]*4])
        gain=route19.timing(np.ones(mask.shape),mask,paid)
        np.testing.assert_allclose(gain.mean(1),0.,atol=1e-14)
        self.assertFalse(gain[:,3].any())

    def test_false_post_or_bill_or_forecast(self):
        data=artificial(191101)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'synthetic.npz'
            for key,idx in [('panel_act',(0,1)),('ledger',(1,2,3,0,2)),
                            ('panel',(1,3,1,1,0,2)),('panel',(0,0,1,0,0,2)),
                            ('reset',(1,0,0,0,2)),('scores',(1,0,0,1)),
                            ('predictions',(1,0,0,0,1))]:
                previous=data[key][idx]
                data[key][idx]+=1
                np.savez(p,**data)
                self.assertRaises(AssertionError,route19.extract,p,191101)
                data[key][idx]=previous

    def test_holm_and_direction(self):
        tests={str(i):dict(p=p,low=1.,series=[1.,1.,1.,0.]) for i,p in
               enumerate([.002,.01,.01,.02,.08])}
        self.assertFalse(route19.adjust(tests))
        np.testing.assert_allclose([r['holm'] for r in tests.values()],[.01,.04,.04,.04,.08])
        tests['0']['series']=[1.,1.,0.,0.]
        route19.adjust(tests)
        self.assertFalse(tests['0']['passed'])

    def test_veto_and_reserve(self):
        eligible=paid=np.array([[True]])
        prior=np.array([[1]])
        post=np.array([[0]])
        no_trial=np.array([[[1.,2.]]])
        carry=np.array([[[1.5,2.1]]])
        value,base,revision=route19.decompose(eligible,paid,prior,post,no_trial,carry)
        self.assertAlmostEqual(float(value[0,0]),.5)
        self.assertAlmostEqual(float(base[0,0]),-.5)
        self.assertAlmostEqual(float(revision[0,0]),.6)

    def test_uncertainty_can_withhold_beneficial_trial(self):
        item=route19.calibration(np.array([[.2]]),np.array([[.5]]),np.array([[-.05]]),
                                 np.array([[.15]]),np.array([[True]]))
        self.assertEqual(item['reversed']['events'],1)
        self.assertEqual(item['mean_reversed'],.15)
        self.assertIsNone(item['precision'])


if __name__=='__main__':
    unittest.main()
