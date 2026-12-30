"""Synthetic edge cases for D-routing-16."""
from itertools import permutations
import unittest
from pathlib import Path
import tempfile
import json
from contextlib import redirect_stdout
import io
import numpy as np
import route16 as r


class Routing(unittest.TestCase):
    def test_ties(self):
        y = np.array([[0,0],[1,1],[0,1],[1,0],[-1,-1]])
        full,a,t = r.choose(y)
        np.testing.assert_array_equal(full,[0,1,2,1,0])
        np.testing.assert_array_equal(a,[0,1,0,1,0])
        np.testing.assert_array_equal(t,[0,2,2,0,0])

    def test_conditional_permutation(self):
        order = np.array([[0,0,1,2,2],[0,1,1,0,0],[0]*5,[1,1,2,1,2]])
        y = np.random.default_rng(16).normal(size=(4,5,3))
        cond,all_slots = r.permute(order,y)
        for ix,line in enumerate(order):
            chosen = np.flatnonzero(line)
            mixed = []
            for p in permutations(line[chosen]):
                candidate = line.copy()
                candidate[chosen] = p
                mixed.append(y[ix,np.arange(5),candidate])
            total = [y[ix,np.arange(5),list(p)] for p in permutations(line)]
            np.testing.assert_allclose(np.mean(mixed,0),cond[ix],atol=1.e-13)
            np.testing.assert_allclose(np.mean(total,0),all_slots[ix],atol=1.e-13)
        np.testing.assert_allclose(cond[order==0],y[...,0][order==0])

    def test_mixed_permutation_changes_direction(self):
        y = np.array([[[0,-2,2],[0,2,-2]]])
        self.assertEqual(r.permute(np.array([[1,2]]),y)[0].mean(),0.)
        self.assertEqual(r.select(y,np.array([[1,2]])).mean(),-2.)
        self.assertEqual(r.select(y,np.array([[2,1]])).mean(),2.)

    def test_zero_competitors(self):
        nothing = np.zeros((12,4),dtype=bool)
        self.assertIsNone(r.counts(nothing,nothing)['rate'])
        self.assertEqual(r.counts(~nothing,nothing)['rate'],0.)

    def test_no_training_variation(self):
        x,y = np.ones((8,2,4)),np.full((8,2,2),.15)
        model = r.fit(x,y,5)
        pred = r.apply(model,np.zeros_like(x))
        np.testing.assert_allclose(pred,.15,rtol=0,atol=1.e-14)

    def test_masked_linear_reconstruction(self):
        rng = np.random.default_rng(16)
        x,y = rng.normal(size=(4,5,7)),rng.normal(size=(4,5,2))
        m = r.fit(x,y,7001)
        np.testing.assert_allclose(r.apply(m,x).mean((0,1)),y.mean((0,1)),atol=1.e-14)
        np.testing.assert_allclose(r.apply(m,x[:,::-1]),r.apply(m,x)[:,::-1],atol=1.e-14)

    def test_degenerate_estimates(self):
        zero = r.estimate(np.zeros(12))
        self.assertEqual(zero['p'],1.)
        self.assertFalse(r.family(dict(none=zero)))
        self.assertTrue(r.family(dict(positive=r.estimate(np.ones(12)))))
        self.assertFalse(r.family(dict(negative=r.estimate(-np.ones(12)))))

    def test_holm_is_monotone(self):
        z = {k:dict(p=v,low=1.,by_series=[1,1,1,1])
             for k,v in zip('abc',[.018,.021,.027])}
        self.assertFalse(r.family(z))
        for row in z.values():
            self.assertAlmostEqual(row['holm'],.054)

    def test_one_series_only(self):
        q = dict(item=dict(p=.01,low=.1,by_series=[1.,0.,0.,0.]))
        self.assertFalse(r.family(q))


def case(train):
    """No Life data, only shape-accurate synthetic examples."""
    rng = np.random.default_rng(int(train))
    b = 48 if train else 24
    n = 4*b
    start = 163001 if train else 163101
    ids = np.array([(j,k,j+1000) for j in range(start,start+4) for k in range(b)])
    x = rng.random((n,8,14))
    x[...,0] = rng.choice([3,6,9,12],(n,1))
    x[...,1] = rng.random((n,1))
    for k,j in ((4,5),(1,6),(2,7)):
        x[:,j] = x[:,k]
    obs = rng.random((n,8,3))
    probe = rng.random((n,8,2,7))
    k = x[...,0]
    u,v = k*(k+6),(k+3)*(k+9)
    a = 240*u+24000
    t = 1360*(u+v)+240*u
    fees = np.stack((0*k,a,t,a+t,t+t),axis=2)
    arr = np.zeros((n,8,5,2,6))
    arr[...,0] = fees[...,None]
    pool = 7200*v[...,None,None,None]-arr
    cost = 1200*np.stack([u,v],-1)[:,:,None,:,None]
    steps = pool//cost
    mac = arr+cost*steps
    mac[...,0] += 20000
    return dict(seeds=ids,x=x,probe=probe,obs=obs,fees=fees.astype(int),steps=steps.astype(int),
                mac=mac.astype(int),current=rng.random(mac.shape),old=rng.random(mac.shape))


class Pipeline(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.test = self.root/'test.npz'
        self.train = self.root/'train.npz'
        self.d = case(False)
        np.savez(self.test,**self.d)
        np.savez(self.train,**case(True))

    def test_blind_order(self):
        _,router,_ = r.fit_models(self.train)
        _,before = r.lock_order(self.test,router)
        np.savez(self.test,x=self.d['x'],seeds=self.d['seeds'])
        _,after = r.lock_order(self.test,router)
        np.testing.assert_array_equal(before['order'],after['order'])

    def test_blind_final(self):
        heads,router,_ = r.fit_models(self.train)
        x,req = r.lock_order(self.test,router)
        before = r.lock_final(self.test,x,heads,req['order'])
        np.savez(self.test,probe=self.d['probe'],obs=self.d['obs'])
        after = r.lock_final(self.test,x,heads,req['order'])
        np.testing.assert_array_equal(before['decision'],after['decision'])

    def test_unused_signal(self):
        heads,_,_ = r.fit_models(self.train)
        x = self.d['x']
        order = np.ones((1,96,8),int)
        old = r.lock_final(self.test,x,heads,order)
        np.savez(self.test,probe=self.d['probe']*1.e3,obs=self.d['obs'])
        new = r.lock_final(self.test,x,heads,order)
        np.testing.assert_array_equal(old['decision'],new['decision'])

    def test_terminal_heads_unaffected_by_router_outcome(self):
        old,_,_ = r.fit_models(self.train)
        d = case(True)
        d['current'][96:] *= .001
        np.savez(self.train,**d)
        new,_,_ = r.fit_models(self.train)
        for a,b in zip(old,new):
            for key in a:
                np.testing.assert_array_equal(a[key],b[key])

    def test_overcharge(self):
        self.d['mac'][0,0,0,0,0] = 9_000_000
        np.savez(self.test,**self.d)
        with self.assertRaises(AssertionError):
            r.losses(self.test,self.d['x'])

    def test_reject_inequal_state(self):
        self.d['x'][0,1,2] += 1
        np.savez(self.test,**self.d)
        with self.assertRaises(AssertionError):
            r.pre(self.test,False)

    def test_reject_seed_swap(self):
        self.d['seeds'][0,2] = 1
        np.savez(self.test,**self.d)
        with self.assertRaises(AssertionError):
            r.pre(self.test,False)

    def test_independent_rebuild(self):
        import audit16
        out = self.root/'trial'
        with redirect_stdout(io.StringIO()):
            r.run(self.root,out)
            self.assertTrue(audit16.audit(self.root,out))
            f = out/'summary.json'
            d = json.loads(f.read_text())
            d['primary'] = not d['primary']
            f.write_text(json.dumps(d))
            with self.assertRaises(AssertionError):
                audit16.audit(self.root,out)

    def test_run(self):
        out = self.root/'trial'
        with redirect_stdout(io.StringIO()):
            r.run(self.root,out)
        stats = json.loads((out/'summary.json').read_text())
        self.assertEqual(len(stats['main']),3)
        self.assertEqual(len(stats['controls']),5)
        self.assertEqual(sum(stats['policies']['router']['routes']),768)
        with self.assertRaises(FileExistsError):
            r.run(self.root,out)


if __name__=='__main__':
    unittest.main()
