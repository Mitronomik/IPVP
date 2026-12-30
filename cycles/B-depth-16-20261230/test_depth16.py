"""Synthetic fixtures only. No Life data required."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import depth16 as d
import audit16


def synthetic(train,seed=8):
    source,lines = (163001,48) if train else (163101,24)
    rng = np.random.default_rng(seed)
    ids = np.array([(s,i,s+1000) for s in range(source,source+4) for i in range(lines)])
    x = rng.random((len(ids),8,14))
    n = np.repeat(rng.choice([3,6,9,12],(len(ids),1)),8,axis=1)
    x[:,:,0] = n
    x[:,[6,7,5]] = x[:,[1,2,4]]
    u = n*(n+6)
    v = (n+3)*(n+9)
    fee = 1360*(u+v)+240*u
    a = 240*u+24000
    fees = np.stack((np.zeros_like(n),a,fee,a+fee,2*fee),axis=-1)
    shape = len(ids),8,5,2,6
    step = 1200*np.stack([u,v],axis=-1)[:,:,None,:,None]
    credit = np.broadcast_to(6*1200*v[...,None,None,None],shape).copy()
    credit[...,0] -= fees[...,None]
    steps = credit//step
    mac = step*steps
    mac[...,0] += 20000+fees[...,None]
    return dict(seeds=ids,x=x,probe=rng.random((len(ids),8,2,7)),fees=fees,
                current=rng.random(shape),old=rng.random(shape),mac=mac,steps=steps)


class Selection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = synthetic(True,21)
        cls.test = synthetic(False,22)
        cls.models,cls.crossfit = d.train_models(cls.train)
        cls.x = cls.test['x']
        cls.p = cls.test['probe']
        cls.fee = cls.test['fees'][:,:,2]
        cls.order = d.decide(cls.models,cls.x,cls.p[:,:,0],cls.fee)

    def test_overlap(self):
        z = synthetic(False)
        z['seeds'][0,0] = 163001
        with self.assertRaises(AssertionError):
            d.ledger(z,False)

    def test_identical_prefix(self):
        z = synthetic(False)
        z['x'][3,7,-1] += .02
        with self.assertRaises(AssertionError):
            d.ledger(z,False)

    def test_unpaid(self):
        z = synthetic(False)
        z['fees'][1,3,4] -= 1
        with self.assertRaises(AssertionError):
            d.ledger(z,False)

    def test_fee_uses_full_probe(self):
        n = self.x[...,0]
        np.testing.assert_array_equal(self.fee,1600*n*(n+6)+1360*(n+3)*(n+9))
        np.testing.assert_allclose(d.offset(self.fee)[:,:,2,0],self.fee*15*5e-10)

    def test_unseen_T2(self):
        unseen = self.p.copy()
        unseen[:,:,1] = np.nan
        other = d.decide(self.models,self.x,unseen[:,:,0],self.fee)
        for k in self.order:
            np.testing.assert_array_equal(other[k],self.order[k])

    def test_no_purchase_needs_no_T2(self):
        p = self.p.copy()
        p[:,:,1] = np.nan
        no = {**self.order,'buy':np.zeros_like(self.order['buy'])}
        a = d.execute(self.models,self.x,p,no)
        np.testing.assert_array_equal(a,np.broadcast_to((no['one']>0)[:,:,None],a.shape))

    def test_masked_T2(self):
        buy = np.zeros_like(self.order['buy'])
        buy[::2,:,0,0] = True
        rule = {**self.order,'buy':buy}
        masked = self.p.copy()
        masked[1::2,:,1] = np.nan
        np.testing.assert_array_equal(d.execute(self.models,self.x,self.p,rule),
                                      d.execute(self.models,self.x,masked,rule))

    def test_price(self):
        np.testing.assert_array_less(np.diff(self.order['buy'].astype(int),axis=2),1)

    def test_crossfit_labels_not_visible_to_held_predictor(self):
        changed = dict(self.train)
        changed['current'] = changed['current'].copy()
        changed['current'][:48,:,:,1] += 1.
        _,other = d.train_models(changed)
        np.testing.assert_array_equal(other['pred'][:48],self.crossfit['pred'][:48])

    def test_offsets_not_added_twice(self):
        y,_ = d.labels(self.test,96)
        q = self.test
        expected = .8*q['current']+.2*q['old']+5.e-10*q['mac']
        np.testing.assert_allclose(y[:,:,0,0],expected[:,:,2,:,0])
        np.testing.assert_allclose(y[:,:,1,1],expected[:,:,4].mean(-1))

    def test_coverage_threshold(self):
        buy = np.zeros((96,8,3,2),bool)
        g = np.zeros_like(buy,float)
        buy[:12,0] = True
        g[:12,0] = d.EPS
        g[:12,1] = -2*d.EPS
        self.assertFalse(d.coverage(buy,g)['passed'])
        g[:12,0] = 2*d.EPS
        self.assertTrue(d.coverage(buy,g)['passed'])
        buy[11] = True
        self.assertFalse(d.coverage(buy,g)['passed'])

    def test_no_directional_support(self):
        samples = dict(zero=np.zeros(96),loss=-np.ones(96),win=np.ones(96),
                       narrow=np.repeat([1.,1.,0.,0.],24))
        a = d.family(samples,samples.keys())
        self.assertEqual([v['passed'] for v in a.values()],[False,False,True,False])
        self.assertEqual(a['zero']['p'],1.)

    def test_inactive_selection(self):
        y,old = d.labels(self.test,96)
        one = self.order['one']
        yes = np.ones_like(self.order['buy'])
        for b in (yes,~yes):
            act = np.broadcast_to((one>0)[:,:,None],b.shape)
            effects,*rest = d.evaluate(y,old,self.fee,b,one,one,act,self.crossfit['fixed'])
            np.testing.assert_array_equal(effects['permutation'],0.)
            np.testing.assert_array_equal(effects['frozen'],0.)
            np.testing.assert_array_equal(effects['repeat' if b.all() else 'stop'],0.)

    def test_end_to_end_and_changed_summary(self):
        with tempfile.TemporaryDirectory() as temp,contextlib.redirect_stdout(io.StringIO()):
            root = Path(temp)
            out = root/'results'
            np.savez(root/'train.npz',**self.train)
            np.savez(root/'test.npz',**self.test)
            d.run(root,out)
            self.assertTrue(audit16.audit(root,out))
            report = out/'summary.json'
            doc = json.loads(report.read_text())
            doc['primary'] = not doc['primary']
            report.write_text(json.dumps(doc))
            with self.assertRaises(AssertionError):
                audit16.audit(root,out)


if __name__=='__main__':
    unittest.main()
