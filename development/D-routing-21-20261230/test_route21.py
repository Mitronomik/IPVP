"""Synthetic checks of D-routing-21 scoring. No archived outcomes."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from scipy.stats import ttest_1samp
import route21 as r


class Inference(unittest.TestCase):
    def setUp(self):
        self.series = np.repeat(np.arange(4),32)

    def test_constant(self):
        for x in (0.,1.,-1.):
            p = r.paired(np.full(128,x),self.series)
            self.assertEqual(p['p'],float(x==0))
            self.assertEqual(p['low'],x)
            self.assertEqual(p['high'],x)
            self.assertEqual(r.adjust({'r':p}),x>0)

    def test_student(self):
        sample = np.random.default_rng(42).normal(size=128)
        p = r.paired(sample,self.series)
        result = ttest_1samp(sample,0.)
        lo,hi = result.confidence_interval()
        np.testing.assert_allclose([p['mean'],p['p'],p['low'],p['high']],
                                   [sample.mean(),result.pvalue,lo,hi])

    def test_incomplete(self):
        with self.assertRaises(AssertionError):
            r.paired(np.zeros(127),self.series)
        with self.assertRaises(AssertionError):
            r.paired(np.full(128,np.nan),self.series)

    def test_holm(self):
        h = {i:dict(p=p,series=[1.,1.,1.,1.],low=.01) for i,p in enumerate([.002,.01,.01,.8])}
        self.assertFalse(r.adjust(h))
        self.assertEqual([x['holm'] for x in h.values()],[.008,.03,.03,.8])

    def test_series_coverage(self):
        p = r.paired(np.repeat([1.,1.,-.01,-.01],32),self.series)
        self.assertGreater(p['low'],0.)
        self.assertLess(p['p'],.05)
        self.assertFalse(r.adjust({'r':p}))

    def test_count(self):
        x = np.array([[True,True],[True,False],[False,False]])
        self.assertEqual(r.count(x),dict(lines=2,events=3))
        self.assertIsNone(r.avg(x,~np.ones_like(x)))

def fixture(first=211101,seed=8):
    rng = np.random.default_rng(seed)
    ids = np.array([(s,i) for s in range(first,first+4) for i in range(32)])
    shape = 128,3,48
    n = 3+3*(ids[:,1]%2)
    a = rng.integers(11,16,128)
    b = rng.integers(29,35,128)
    t = np.arange(48)
    high = np.stack([(t<a[:,None])|(t>=b[:,None]),t<a[:,None],np.ones((128,48),bool)],axis=1)
    loss = rng.uniform(.002,.12,(128,48,9))
    cause = rng.integers(3,size=(128,48))
    prop = rng.choice([-1,1,2,3,7,8],size=shape+(5,))
    prop[...,0] = -1
    prop[...,0,1] = -1
    scores = rng.uniform(.002,.12,size=prop.shape)
    routes = np.zeros(shape+(13,),int)
    full = routes[...,0]
    for i in range(48):
        before = (full[...,:i]>=2).sum(-1)
        s = scores[...,i,:].copy()
        if i==0:
            s[...,1] = np.inf
        s[...,2:] = np.where((before==16)[...,None],np.inf,s[...,2:])
        full[...,i] = s.argmin(-1)
    routes[...,1] = t>0
    for j in range(3):
        routes[:,:,::3,4+j] = j+2
        routes[...,10+j] = np.where(full>=2,j+2,0)
    routes[:,:,::3,7:9] = 3
    routes[...,9] = full
    routes[:,:,1:,9] = full[:,:,1:][:,:,::-1]
    action = np.zeros_like(routes)
    price = np.zeros_like(routes,dtype=float)
    ix = np.indices(shape[:2])
    for m in range(13):
        prev = np.zeros(shape[:2],int)
        for i in range(48):
            q = routes[:,:,i,m]
            offer = prop[ix[0],ix[1],i,q]
            new = np.where(offer<0,prev,offer)
            action[:,:,i,m] = new
            price[:,:,i,m] = loss[ix[0],i,new]+(q>=2)*.0006+(new!=prev)*.00025
            prev = new
    return dict(seeds=ids,width=n,bounds=np.stack([a,b],-1),high=high,loss=loss,cause=cause,
                proposal=prop,scores=scores,modes=np.array(r.MODES),route=routes,action=action,J=price)


class Policy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = fixture()

    def test_scoring(self):
        report,v = r.analyze(self.d,211101)
        np.testing.assert_allclose(v['line_J'],self.d['J'].mean((1,2)))
        self.assertAlmostEqual(report['policy']['full']['J'],self.d['J'][...,0].mean())
        self.assertTrue(report['coverage'])
        self.assertEqual(report['groups']['all']['paid']['events'],(self.d['route'][...,0]>=2).sum())
        self.assertAlmostEqual(report['controls']['type_self']['mean'],
                               self.d['J'][...,10].mean()-self.d['J'][...,0].mean())

    def test_carry(self):
        loss = np.ones((1,4,9))
        p = np.full((1,2,4,5),-1)
        p[:,:,0,3] = 8
        p[:,:,2,1] = 8
        p[:,:,3,1] = 7
        q = np.array([[[3,0,1,1],[0,0,0,1]]])
        a,prev,parts = r.replay(loss,p,q)
        np.testing.assert_array_equal(a,[[[8,8,8,7],[0,0,0,7]]])
        np.testing.assert_array_equal(prev,[[[0,8,8,8],[0,0,0,0]]])
        np.testing.assert_array_equal(parts[...,2]>0,[[[1,0,0,1],[0,0,0,1]]])
        self.assertAlmostEqual(parts[...,1].sum(),.0006)

    def test_no_route_after_cap(self):
        q = self.d['route'][...,0]
        _,feasible = r.validate(self.d,211101)
        before = (q>=2).cumsum(-1)-(q>=2)
        self.assertTrue((before>=16).any())
        self.assertFalse(feasible[before>=16,2:].any())
        local = r.local(self.d,feasible)
        self.assertFalse(local['missed'][before>=16].any())
        self.assertTrue((local['oracle'][before>=16]<2).all())

    def corrupt(self,key,index,value):
        alt = self.d[key].copy()
        alt[index] = value
        with self.assertRaises(AssertionError):
            r.analyze({**self.d,key:alt},211101)

    def test_invalid_tariff(self):
        self.corrupt('J',(0,1,1,2),1.)

    def test_mask(self):
        self.corrupt('route',(0,0,0,0),1)

    def test_wrong_action(self):
        self.corrupt('action',(0,0,0,3),7)

    def test_illegal_address(self):
        self.corrupt('proposal',(0,0,0,2),5)

    def test_series(self):
        self.corrupt('seeds',(1,0),211501)

    def test_unmatched_purchase(self):
        self.corrupt('route',(0,1,0,10),2 if self.d['route'][0,1,0,10]==0 else 0)

    def test_shuffle_change(self):
        self.corrupt('route',(0,0,1,9),int((self.d['route'][0,0,1,9]+1)%5))

    def test_graph(self):
        self.corrupt('high',(0,0,24),True)

    def test_scores(self):
        self.corrupt('scores',(0,0,0,0),np.nan)

    def test_wrong_schedule(self):
        self.corrupt('route',(0,0,0,5),4)

    def test_denied_restart(self):
        a,b = r.analyze(self.d,211101)
        group = a['groups']['after_pause']
        matches = []
        q = b['route']
        for k,w in np.ndindex(q.shape[:2]):
            last = None
            spent = 0
            for t,code in enumerate(q[k,w]):
                if last is not None and t-last>3 and spent<16:
                    matches.append(code)
                if code>=2:
                    last = t
                    spent += 1
        self.assertEqual(len(matches),group['n']['events'])
        self.assertEqual(sum(m>=2 for m in matches),group['paid']['events'])


class Archive(unittest.TestCase):
    def test_audit(self):
        import audit21
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root/'out'
            np.savez(root/'test.npz',**fixture(211101))
            np.savez(root/'confirm.npz',**fixture(211201,seed=108))
            with redirect_stdout(io.StringIO()):
                r.run(root,out)
                audit21.verify(root,out)
                with self.assertRaises(FileExistsError):
                    r.run(root,out)
                data = json.loads((out/'summary.json').read_text())
                data['test']['main']['clock']['p'] = 1.5
                (out/'summary.json').write_text(json.dumps(data))
                with self.assertRaises(AssertionError):
                    audit21.verify(root,out)

    def test_tamper(self):
        import audit21
        d = fixture(211101)
        report,v = r.analyze(d,211101)
        v['fixed'][0,2,47,0] += .003
        with self.assertRaises(AssertionError):
            audit21.check(d,v,report)

    def test_regret_tamper(self):
        import audit21
        d = fixture(211101)
        report,v = r.analyze(d,211101)
        v['regret'][0,0,1] += .003
        with self.assertRaises(AssertionError):
            audit21.local(d,v)


class IndependentReplay(unittest.TestCase):
    @staticmethod
    def simple():
        import replay21 as m
        d = fixture(211101)
        # One short batch. Zero logits imply keep, except where schedules force a choice.
        n = 4
        d = {k:v[:n] if k!='modes' else v for k,v in d.items()}
        d['loc'] = np.zeros((n,48),int)
        d['alarm'] = np.zeros((n,48,2))
        d['sigma'] = np.zeros((n,48,3))
        d['witness'] = np.ones((n,48),int)
        d['cue'] = np.ones((n,3,48),int)
        d['cue'][...,0] = -1
        d['honest'] = d['cue']==1
        d['probe'] = np.tile([1,7,8],(n,48,1))
        d['diag'] = np.tile([0,1,2],(n,48,1))
        d['proposal'][:] = [-1,7,1,7,8]
        d['proposal'][:,:,0,1] = -1
        d['scores'][:] = 0.
        d['selected'] = np.full((n,3,48),-1)
        full = d['route'][...,0]
        full[:] = 0
        d['route'][...,9:] = 0
        d['route'][:,:,::3,8] = 2
        slots,kinds,_ = m.schedules(550,full)
        d['route'][...,7] = np.where(slots,kinds,0)[:,None]
        for j in range(13):
            a,_,p = r.replay(d['loss'],d['proposal'],d['route'][...,j])
            d['action'][...,j] = a
            d['J'][...,j] = p.sum(-1)
        w={'final_'+k:np.zeros(shape) for k,shape in zip('abce',((21,24),(24,),(24,4),(4,)))}
        return d,w

    def test_controller(self):
        import replay21 as m
        d,w = self.simple()
        self.assertEqual(m.replay(d,w,550),0.)

    def test_scores_tampering(self):
        import replay21 as m
        d,w = self.simple()
        d['scores'][2,1,11,3] = 1.e-6
        with self.assertRaises(AssertionError):
            m.replay(d,w,550)

    def test_wrong_memory(self):
        import replay21 as m
        d,w = self.simple()
        d['witness'][2,39] = 0
        with self.assertRaises(AssertionError):
            m.replay(d,w,550)

    def test_paid_peek(self):
        import replay21 as m
        d,w = self.simple()
        d['selected'][0,1,5] = 0
        with self.assertRaises(AssertionError):
            m.replay(d,w,550)

    def test_ledger(self):
        import export21
        import csv
        import gzip
        d,w = self.simple()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = {}
            for part in ('test','confirm'):
                np.savez(root/(part+'.npz'),**d)
                shape = d['cue'].shape
                fake = dict(seeds=d['seeds'],route=d['route'][...,0],fixed=np.zeros((*shape,3)),
                            freq=np.tile([48,0,0,0,0],(*shape[:2],1)))
                fake.update({k:np.zeros(shape) for k in ('free','gain','changed','missed','oracle','regret')})
                data.update({part+'_'+k:v for k,v in fake.items()})
            np.savez(root/'paired.npz',**data)
            export21.run(root,root,root/'tables')
            with gzip.open(root/'tables/test.csv.gz','rt') as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows),4*3*48)
            self.assertEqual(rows[0]['cue'],'-1')
            self.assertEqual(rows[-1]['world'],'HHH')
            self.assertEqual(rows[-1]['slots_before'],'16')


if __name__=='__main__':
    unittest.main()
