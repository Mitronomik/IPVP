"""D-routing-17 synthetic, non-exam unit tests."""
from pathlib import Path
import tempfile
import unittest
import numpy as np
import route17 as r
import audit17
import json
from contextlib import redirect_stdout
import io


class Stats(unittest.TestCase):
    def test_constants(self):
        for x,p,passed in [(0.,1.,False),(-.1,0.,False),(.1,0.,True)]:
            row = r.estimate(np.full(128,x))
            self.assertEqual(row['p'],p)
            self.assertEqual(r.holm({'x':row}),passed)

    def test_holm_running_max(self):
        rows = {k:dict(p=p,low=.01,series=[1.,1.,1.,1.]) for k,p in zip('abc',[.018,.021,.027])}
        self.assertFalse(r.holm(rows))
        for row in rows.values():
            self.assertAlmostEqual(row['holm'],.054)

    def test_holm_independent_families(self):
        row = dict(p=.04,low=.01,series=[1.,1.,1.,0.])
        self.assertTrue(r.holm({'a':row.copy()}))
        self.assertFalse(r.holm({'a':row.copy(),'b':row.copy()}))

    def test_series_coverage(self):
        a,b = np.ones(64),np.zeros(64)
        self.assertFalse(r.holm({'x':r.estimate(np.r_[a,b,a,b])}))
        self.assertTrue(r.holm({'x':r.estimate(np.r_[a,b,a,a])}))

    def test_sign_counts(self):
        x = r.estimate(np.array([1.,0.,-2.,-3.]))
        self.assertEqual([x['wins'],x['losses']],[1,2])
        self.assertAlmostEqual(x['mean'],-1.)

    def test_no_flattening(self):
        for bad in [np.ones((4,4)),np.ones(6),np.array([np.nan]*4),np.zeros(0)]:
            with self.assertRaises(ValueError):
                r.estimate(bad)

    def test_non_numeric_or_nonfinite(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/'fake.npz'
            for bad in [[object()],[np.inf]]:
                np.savez(p,x=bad)
                with self.assertRaises(ValueError):
                    r.read(p)


def example():
    ids = np.array([(j,k) for j in range(171101,171105) for k in range(32)])
    z = np.zeros((128,9,5,16))
    law = np.tile([0,0,1,1,0],(128,1))
    gap = np.tile([0,1,1,4,4],(128,1))
    scores = np.zeros((128,9,5,3))
    scores[...,0] = 1.
    z[...,5:7] = -1
    for name,i in r.ID.items():
        w = 3+3*(ids[:,1]%2)
        for t in range(5):
            n = w.copy()
            paid = (name=='allT' or (name not in ('direct','fixed') and t==0))
            arm = np.full(128,2 if paid else 0)
            if name=='full' and t==2:
                arm.fill(2)
                scores[:,i,t,2] = 2.
            if name=='full' and t==3:
                arm.fill(1)
                scores[:,i,t,1] = 2.
            if name=='full' and t==4:
                arm.fill(2)
                scores[:,i,t,2] = 2.
            arm[n==12] = 0
            move = ((arm==1)|((arm==2)&(t==2))).astype(int)
            w = n+3*move
            z[:,i,t,:4] = np.column_stack((n,w,arm,move))
            reserve = 0 if name=='fixed' else 12000
            fee = (arm==2)*(1600*n*(n+6)+1360*(n+3)*(n+9))
            between = gap[:,t]*1200*n*(n+6)
            unit = 1200*w*(w+6)
            steps = (810000-reserve-fee)//unit
            z[:,i,t,11:15] = np.column_stack((120000+between+fee+steps*unit,steps,fee,between))
    return dict(seeds=ids,law=law,gap=gap,log=z,scores=scores,prior=scores[:,[4]*9].copy())


class Flow(unittest.TestCase):
    def setUp(self):
        self.data = example()
        self.log = self.data['log']
        self.prior = self.data['prior']

    def test_allowed_routes(self):
        r.validate(self.data)
        report,paired = r.analyze(self.log,self.prior)
        self.assertEqual(len(paired),7)
        self.assertEqual(report['policies']['full']['forced'],64)
        self.assertEqual(report['coverage']['revised'],dict(n=192,lines=128))
        self.assertEqual(report['coverage']['drop_T']['n'],0)
        self.assertEqual(report['coverage']['lag']['n'],192)
        self.assertEqual(report['first_difference']['frozen'],[0,0,0,128,0,0])

    def test_last_window(self):
        d = self.log.copy()
        d[:,0,:2,9] += .2
        a = r.analyze(d,self.prior)[1]
        b = r.analyze(self.log,self.prior)[1]
        for k in r.PRIMARY:
            np.testing.assert_array_equal(a['late_'+k],b['late_'+k])
        for k in r.EXTRA:
            np.testing.assert_allclose(a['all_'+k]-b['all_'+k],-.064,atol=1.e-14)

    def test_never_choose_t_when_capped(self):
        self.log[1,0,4,2] = 2
        with self.assertRaises(AssertionError):
            r.validate(self.data)

    def test_common_start(self):
        self.data['scores'][0,4,0] += .2
        with self.assertRaises(AssertionError):
            r.validate(self.data)

    def test_incomplete_pairs(self):
        self.data['gap'][0,1] = 4
        with self.assertRaises(AssertionError):
            r.validate(self.data)

    def test_tariff(self):
        for j in (11,12,13,14,15):
            self.log[0,4,0,j] += 1
            with self.assertRaises(AssertionError):
                r.validate(self.data)
            self.log[0,4,0,j] -= 1

    def test_forced_cases_excluded(self):
        self.prior[:,0,:,2] = 12.
        report,_ = r.analyze(self.log,self.prior)
        self.assertEqual(report['coverage']['add_T']['n'],0)
        self.assertEqual(report['coverage']['drop_T']['n'],256)

    def test_low_support(self):
        report,_ = r.analyze(self.log,self.data['scores'])
        self.assertFalse(report['enough'])
        self.assertFalse(report['practical'])
        self.assertFalse(report['primary'])

    def test_zero_effect_order(self):
        first = r.margins(self.log[:,4],self.log[:,4])
        self.assertEqual(first,[128,0,0,0,0,0])

    def test_intermediate_losses(self):
        report,paired = r.analyze(self.log,self.prior)
        for key,row in report['contributions'].items():
            self.assertAlmostEqual(sum(row),paired[key].mean())

    def test_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)
            out = src/'results'
            np.savez(src/'test.npz',**self.data)
            with redirect_stdout(io.StringIO()):
                r.run(src,out)
            self.assertEqual(len((out/'paired.csv').read_text().splitlines()),129)
            with self.assertRaises(FileExistsError):
                r.run(src,out)


    def test_audit_summary_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)
            out = src/'results'
            np.savez(src/'test.npz',**self.data)
            with redirect_stdout(io.StringIO()):
                r.run(src,out)
                audit17.audit(src,out)
            p = out/'summary.json'
            original = json.loads(p.read_text())
            original['coverage']['lag']['lines'] -= 1
            p.write_text(json.dumps(original))
            with self.assertRaises(AssertionError):
                audit17.audit(src,out)

    def test_audit_tariff_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)
            out = src/'results'
            np.savez(src/'test.npz',**self.data)
            with redirect_stdout(io.StringIO()):
                r.run(src,out)
            self.log[2,0,1,11] += 1
            np.savez(src/'test.npz',**self.data)
            with self.assertRaises(AssertionError):
                audit17.audit(src,out)


if __name__=='__main__':
    unittest.main()
