"""Synthetic panels for D-routing-18. Does not read Life-H18 files."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import audit18
import route18


def artificial(seed):
    ids=np.array([(seed+s,i) for s in range(4) for i in range(32)])
    modes=np.array(['full','commit','direct'])
    log=np.zeros((128,3,4,10))
    scores=np.zeros((128,3,4,3))
    panel=np.zeros((128,4,2,2,4,4))
    post=np.full((128,4),-1)
    ledger=np.zeros((128,3,4,4,4))

    def block(n,pay,action,err):
        result=[]
        for h in range(4):
            lump=0 if h else 12000+(0 if not pay else {3:180000,6:367920}[n])
            unit={3:32400,6:86400,9:162000}[n+3*action]
            steps=(810000-lump)//unit
            result.append([err,err,steps*unit+lump,steps])
        return result

    for i in range(128):
        for m in range(3):
            n=3+3*(i%2)
            for d in range(4):
                # Spend only at d=1. The paid counterfactual is worse elsewhere.
                eligible=n<9
                pay=eligible and d==1 and m<2
                act=int(pay and m==0)
                score=np.array([1.,0.,2. if d==1 else 0.])
                scores[i,m,d]=score
                fee={3:180000,6:367920}[n] if pay else 0
                log[i,m,d,:7]=[2*int(pay),act,n,n+3*act,0,fee,12000]
                if m==0 and eligible:
                    post[i,d]=int(d==1)
                for q in range(2 if eligible else 1):
                    for a in range(2 if eligible else 1):
                        error=1.+q*.1-q*a*(.2+.001*i)
                        record=block(n,q,a,error)
                        if m==0:
                            panel[i,d,q,a]=record
                        if q==pay and a==act:
                            ledger[i,m,d]=record
                n+=3*act
    return dict(seeds=ids,modes=modes,log=log,scores=scores,panel=panel,
                panel_act=post,ledger=ledger)


class RouteTests(unittest.TestCase):
    def setUp(self):
        self.target=artificial(181101)

    def evaluate(self):
        d=self.target
        return route18.analyze(d['seeds'],d['log'],d['ledger'],d['panel'],d['panel_act'])

    def test_synthetic_success_and_independent_audit(self):
        with tempfile.TemporaryDirectory() as work,redirect_stdout(io.StringIO()):
            tree=Path(work)
            np.savez(tree/'test.npz',**self.target)
            np.savez(tree/'confirm.npz',**artificial(181201))
            route18.run(tree,tree/'out')
            audit18.audit(tree,tree/'out')
            result=json.loads((tree/'out'/'summary.json').read_text())
            self.assertTrue(result['passed'])
            s=result['test']
            self.assertEqual(s['counts']['capped']['events'],128)
            self.assertEqual(s['counts']['changed']['events'],128)
            self.assertEqual(s['decisions']['precision'],1.)
            self.assertEqual(s['decisions']['recall'],1.)
            s['counts']['paid']['events']+=1
            (tree/'out'/'summary.json').write_text(json.dumps(result))
            self.assertRaises(AssertionError,audit18.audit,tree,tree/'out')

    def test_no_paid_trials(self):
        self.target['log'][:,0,:,0]=0
        summary,data=self.evaluate()
        self.assertFalse(summary['coverage'])
        self.assertFalse(summary['passed'])
        self.assertIsNone(summary['decisions']['precision'])
        self.assertIsNone(summary['decisions']['mean_changed'])
        self.assertEqual(summary['tests']['revision']['p'],1.)
        self.assertFalse(data['paired'][:,:3].any())

    def test_fixed_timing_margin(self):
        # Constant benefit within line has no timing value even with omissions.
        self.target['panel'][...,0]=0.
        self.target['panel'][...,1]=0.
        self.target['panel'][...,2]=0.
        self.target['panel'][:,:,0,:, :,0]=.5
        _,data=self.evaluate()
        np.testing.assert_allclose(data['paired'][:,2],0.,atol=1e-14)
        self.assertTrue((data['paired'][:,1]>0).all())

    def test_false_post_or_bill(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'synthetic.npz'
            for key,idx in [('panel_act',(0,1)),('ledger',(1,2,3,0,2)),
                            ('panel',(1,3,1,1,0,2)),('panel',(0,0,1,0,0,2))]:
                self.target[key][idx]+=1
                np.savez(p,**self.target)
                self.assertRaises(AssertionError,route18.extract,p,181101)
                self.target[key][idx]-=1

    def test_holm_and_direction(self):
        tests={str(i):dict(p=p,low=1.,series=[1.,1.,1.,0.]) for i,p in
               enumerate([.002,.01,.01,.02,.08])}
        self.assertFalse(route18.adjust(tests))
        np.testing.assert_allclose([r['holm'] for r in tests.values()],[.01,.04,.04,.04,.08])
        tests['0']['series']=[1.,1.,0.,0.]
        route18.adjust(tests)
        self.assertFalse(tests['0']['passed'])


if __name__=='__main__':
    unittest.main()
