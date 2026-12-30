"""Synthetic-only tests. No access to Life-H16 input files."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import time16 as net
from audit16 import audit

EQ = np.testing.assert_array_equal


def fixture(size):
    first = 163001 if size==48 else 163101
    ids = np.array([(s,i,s+1000) for s in range(first,first+4) for i in range(size)])
    rng = np.random.default_rng(first+1)
    n = len(ids)
    x = rng.random((n,8,14))
    x[...,0] = rng.choice([3,6,9,12],(n,1))
    x[...,1] = .06
    for i,j in net.PAIRS:
        x[:,j] = x[:,i]
    p = rng.random((n,8,2,7))
    p[...,3],p[...,6] = p[...,1]-p[...,2],p[...,4]-p[...,5]
    w = x[...,0].astype(int)
    a,b = w*(w+6),(w+3)*(w+9)
    f = 1360*(a+b)+240*a
    q = 240*a+24000
    fees = np.stack((f*0,q,f,f+q,2*f),-1)
    shape = n,8,5,2,6
    current,old = rng.random(shape),rng.random(shape)
    mac = np.empty(shape,dtype=np.int64)
    steps = np.empty_like(mac)
    for i in range(6):
        paid = 0 if i else fees
        step_cost = np.stack([a,b],-1)[:,:,None,:]*1200
        steps[...,i] = (7200*b[...,None]-paid)[...,None]//step_cost
        mac[...,i] = steps[...,i]*step_cost
        if not i:
            mac[...,i] += fees[...,None]+20000
    return dict(seeds=ids,x=x,probe=p,mac=mac,current=current,old=old,fees=fees,steps=steps)


class Temporal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train,cls.test = fixture(48),fixture(24)
        d = cls.train
        y = (.8*d['current']+.2*d['old']+5.e-10*d['mac']).mean(-1)[:,:,[0,2]]
        cls.archive,cls.terminal,cls.gates = net.learn(d['x'],d['probe'][:,:,0],y)

    def test_symmetric_order(self):
        x = self.test['x']
        m = self.gates['unordered']
        EQ(net.predict(x,m,'unordered'),net.predict(net.swap(x),m,'unordered'))

    def test_last_block(self):
        x = self.test['x']
        y = x.copy()
        y[...,2:10] = .1
        m = self.gates['last']
        EQ(net.predict(x,m,'last'),net.predict(y,m,'last'))

    def test_order_changes_forecast(self):
        x = self.test['x']
        m = self.gates['ordered']
        self.assertGreater(abs(net.predict(x,m)-net.predict(net.swap(x),m)).max(),1.e-6)

    def test_hidden_shared(self):
        for k in ('unordered','last'):
            for tag in ('mu','sd','w','b'):
                EQ(self.gates[k][tag],self.gates['ordered'][tag])

    def test_constant_threshold(self):
        x = self.test['x']
        for target in (-1.,0.,1.):
            rule = net.simple_rule(x,np.full(x.shape[:2],target))
            EQ(rule,[-1.,float(target>0),float(target>0)])

    def test_threshold_split(self):
        x = self.test['x']
        y = np.where(x[...,11]<=.4,1,-1)
        cut,left,right = net.simple_rule(x,y)
        EQ(np.where(x[...,11]<=cut,left,right),y>0)

    def test_gate_invariance(self):
        x = self.test['x']
        s,_ = net.ask(x,self.gates,self.archive['rule'])
        for i,j in net.PAIRS:
            EQ(s[:,i],s[:,j])
        EQ(s[:,:,4].sum(-1),s[:,:,0].sum(-1))

    def test_unordered_no_probe(self):
        x,p = self.test['x'],self.test['probe']
        no = np.zeros((96,8,9),int)
        EQ(net.decide(x,p[:,:,0],no,self.terminal)[0],net.decide(x,p[:,:,1],no,self.terminal)[0])

    def test_blind_no_probe_information(self):
        x,p = self.test['x'],self.test['probe']
        yes = np.ones((96,8,9),int)
        a,b = [net.decide(x,p[:,:,k],yes,self.terminal)[0] for k in range(2)]
        EQ(a[:,:,7],b[:,:,7])
        EQ(a[:,[4,5],8],a[:,[5,4],0])
        self.assertTrue((a[:,:,0]!=b[:,:,0]).any())

    def test_gate_separation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'inputs.npz'
            np.savez(path,x=self.test['x'],seeds=self.test['seeds'])
            ids,x = net.prefix(path,False)
            EQ(ids,self.test['seeds'])
            s,_ = net.ask(x,self.gates,self.archive['rule'])
            EQ(s[...,5],0)
            EQ(s[...,6],1)

    def test_bad_identifiers(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'inputs.npz'
            np.savez(path,x=self.test['x'],seeds=self.test['seeds'][::-1])
            with self.assertRaises(AssertionError):
                net.prefix(path,False)

    def test_wrong_twin_prefix(self):
        x = self.test['x'].copy()
        x[0,5,13] += .001
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'inputs.npz'
            np.savez(path,x=x,seeds=self.test['seeds'])
            with self.assertRaises(AssertionError):
                net.prefix(path,False)

    def test_no_evidence(self):
        a,b = net.evaluate(np.zeros(96)),net.evaluate(-np.ones(96))
        self.assertFalse(net.holm({'zero':a,'harm':b}))
        self.assertFalse(a['passed'])
        self.assertEqual(a['p'],1.)
        self.assertFalse(b['passed'])

    def test_series_criterion(self):
        c = net.evaluate(np.repeat([100,100,0,0],24))
        self.assertGreater(c['low'],0.)
        self.assertFalse(net.holm({'series':c}))

    def test_complete_reconstruction_and_mutation(self):
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            out = root/'experiment'
            np.savez(root/'train.npz',**self.train)
            np.savez(root/'test.npz',**self.test)
            net.run(root,out)
            self.assertTrue(audit(root,out))
            doc = json.loads((out/'summary.json').read_text())
            doc['primary'] = not doc['primary']
            (out/'summary.json').write_text(json.dumps(doc))
            with self.assertRaises(AssertionError):
                audit(root,out)
            with self.assertRaises(FileExistsError):
                net.run(root,out)


if __name__=='__main__':
    unittest.main()
