"""Synthetic lineage and integrity tests. No held-out trials are required."""
from pathlib import Path
import tempfile
import unittest
import numpy as np
from scipy import stats

import time21 as calc

EQ = np.testing.assert_array_equal


class Inference(unittest.TestCase):
    def setUp(self):
        self.groups = np.repeat([3,5,7,9],32)

    def test_constant_no_effect(self):
        x = calc.paired(np.zeros(128),self.groups)
        self.assertFalse(calc.holm(dict(x=x)))
        self.assertEqual((x['p'],x['low'],x['high']),(1,0,0))

    def test_repeated_tiny_values_do_not_fake_variance(self):
        x = calc.paired(np.full(128,0.000153),self.groups)
        self.assertEqual(x['low'],x['high'])
        self.assertTrue(calc.holm(dict(x=x)))

    def test_line_interval(self):
        v = np.cos(np.arange(128)/5)+.01
        x = calc.paired(v,self.groups)
        g = stats.ttest_1samp(v,0)
        np.testing.assert_allclose([x['p'],x['low'],x['high']],[g.pvalue,*g.confidence_interval()])

    def test_fewer_series_rejected(self):
        with self.assertRaises(AssertionError):
            calc.paired(np.arange(128),self.groups//6)

    def test_nonfinite_rejected(self):
        values = np.ones(128)
        values[-1] = np.inf
        with self.assertRaises(AssertionError):
            calc.paired(values,self.groups)

    def test_mixed_direction_rejected(self):
        x = calc.paired(np.repeat([100.,100.,-1.,-1.],32),self.groups)
        self.assertGreater(x['low'],0.)
        self.assertFalse(calc.holm(dict(x=x)))

    def test_holm_running_max(self):
        rows = {k:dict(p=p,low=.1,series=[1]*4) for k,p in enumerate([.003,.014,.013,.012])}
        self.assertTrue(calc.holm(rows))
        np.testing.assert_allclose([r['holm'] for r in rows.values()],[.012,.036,.036,.036])

    def test_significance_unadjusted_is_not_enough(self):
        rows = {k:dict(p=p,low=.1,series=[1]*4) for k,p in enumerate([.024,.012,.02,.031])}
        self.assertFalse(calc.holm(rows))
        self.assertGreater(rows[0]['holm'],.05)

def fixture():
    """Invented scores and routes. Only D-temporal's input contracts are tested."""
    n,t,w = 128,48,3
    seeds = np.array([(s,i) for s in range(211101,211105) for i in range(32)])
    bounds = np.column_stack((11+seeds[:,1]%5,29+seeds[:,1]%6))
    high = np.ones((n,w,t),bool)
    for i,(a,b) in enumerate(bounds):
        high[i,0,a:b] = high[i,1,a:] = False
    honest = high.copy()
    honest[:,:,0] = False
    witness = np.broadcast_to(np.arange(t)%3,(n,t)).copy()
    cause = np.roll(witness,1,axis=-1)
    cue = (cause[:,None,:]+(~honest).astype(int))%3
    cue[:,:,0] = -1
    proposal = np.full((n,w,t,5),-1)
    proposal[:,:,1:,1] = np.where(cue[:,:,1:]==0,1,cue[:,:,1:]+6)
    proposal[...,2:] = [1,7,8]
    scores = np.zeros_like(proposal,float)
    route = np.zeros((n,w,t,3),int)
    route[...,0] = honest
    route[:,:,1:,1] = 1
    route[:,1,17,0] = 3
    route[:,0,17,0] = 3
    action = np.zeros_like(route)
    loss = np.broadcast_to(np.arange(9)/100,(n,t,9)).copy()
    J = np.empty_like(route,float)
    for j in range(t):
        prev = np.zeros_like(action[:,:,0]) if j==0 else action[:,:,j-1]
        q = route[:,:,j]
        x = np.take_along_axis(proposal[:,:,j],q,axis=-1)
        current = np.where(q==0,prev,x)
        action[:,:,j] = current
        J[:,:,j] = current/100 + (q>=2)*.0006 + (current!=prev)*.00025
    return dict(seeds=seeds,bounds=bounds,cause=cause,witness=witness,cue=cue,width=np.full(n,3),
                proposal=proposal,high=high,honest=honest,scores=scores,
                modes=np.array(['full','always','never']),action=action,J=J,route=route,loss=loss)


class Timing(unittest.TestCase):
    def setUp(self):
        self.home = tempfile.TemporaryDirectory()
        self.addCleanup(self.home.cleanup)
        self.path = Path(self.home.name)/'synthetic.npz'

    def load(self,src):
        np.savez(self.path,**src)
        return calc.unpack(self.path,211101)

    def test_return_is_new_run(self):
        src = np.array([[0,0,1,1,0,2,2,2,0,1,2]])
        EQ(calc.transitions(src),[[0,1,2,1,3,2,1,1,3,2,2]])

    def test_line_specific_intervals(self):
        x = np.arange(2*3*48).reshape(2,3,48)
        y = calc.window(x,np.array([12,29]),6)
        EQ(y,np.stack([x[0,:,18:24],x[1,:,35:41]]))

    def test_missing_window_rejected(self):
        with self.assertRaises(AssertionError):
            calc.window(np.ones((2,3,48)),np.array([4,8]),-6)

    def test_paired_contrasts(self):
        result,details = calc.analyze(self.load(fixture()))
        self.assertTrue(result['primary'])
        self.assertFalse(result['practical'])
        EQ(details['contrast'][:,:2],1.)
        self.assertEqual(result['profile']['return']['late']['restore']['events'],768)

    def test_paid_branch_immutable(self):
        x = self.load(fixture())
        EQ(x['alternatives'][:,:2,17],7)
        EQ(x['local'][:,:2,17],np.repeat(x['J'][:,:2,17,:1],2,axis=-1))

    def test_free_shadow_no_carry(self):
        x = self.load(fixture())
        for i in [3,20,78,100]:
            a,b = x['bounds'][i]
            for t in range(a,b):
                if t==17:
                    continue
                prev = x['action'][i,0,t-1,0]
                next_action = x['alternatives'][i,0,t,0]
                self.assertAlmostEqual(x['local'][i,0,t,0],next_action/100+.00025*(prev!=next_action))

    def test_corruption(self):
        for name,index in [('seeds',(1,0)),('honest',(0,1,5)),('high',(7,0,15)),
                           ('witness',(2,1)),('action',(9,2,12,2)),('J',(5,2,10,1)),
                           ('route',(6,1,12,1)),('proposal',(4,1,26,0))]:
            with self.subTest(name=name):
                x = fixture()
                a = x[name]
                a[index] = not a[index] if a.dtype==bool else a[index]+1
                with self.assertRaises(AssertionError):
                    self.load(x)

    def test_no_return_profile(self):
        x = self.load(fixture())
        result,_ = calc.analyze(x)
        self.assertEqual(result['by_cause']['return']['H'],{'events':0,'lines':0})


class Independent(unittest.TestCase):
    def setUp(self):
        self.home = tempfile.TemporaryDirectory()
        self.addCleanup(self.home.cleanup)
        self.root = Path(self.home.name)
        self.src = fixture()
        np.savez(self.root/'test.npz',**self.src)

    def test_synthetic_profiles(self):
        import audit21
        old = audit21.replay(self.src,211101)
        summary = audit21.rebuild(old)
        other,ledger = calc.analyze(calc.unpack(self.root/'test.npz',211101))
        self.assertGreater(audit21.compare(summary,other),200)
        for k in old:
            EQ(old[k],ledger[k])

    def test_ledger_preserved_when_output_exists(self):
        with self.assertRaises(FileExistsError):
            calc.run(self.root,self.root)

    def test_incomplete_files_not_accepted(self):
        from contextlib import redirect_stdout
        from io import StringIO
        with redirect_stdout(StringIO()), self.assertRaises(FileNotFoundError):
            calc.run(self.root,self.root/'dest')
        self.assertFalse((self.root/'dest'/'summary.json').exists())

    def test_summary_integrity(self):
        import audit21
        for bad in (dict(a=0),dict(a=True,b=1),{},dict(a=False),dict(a=1)):
            with self.assertRaises(AssertionError):
                audit21.compare(dict(a=True),bad)

    def test_wrong_border(self):
        import audit21
        self.src['bounds'][16,0] += 1
        with self.assertRaises(AssertionError):
            audit21.replay(self.src,211101)

    def test_action_corruption(self):
        import audit21
        self.src['action'][17,0,40,1] += 1
        with self.assertRaises(AssertionError):
            audit21.replay(self.src,211101)

    def test_budget_violation(self):
        self.src['route'][0,0,:,0] = 2
        np.savez(self.root/'test.npz',**self.src)
        with self.assertRaises(AssertionError):
            calc.unpack(self.root/'test.npz',211101)

    def test_digest_depends_on_input_bytes(self):
        x = self.root/'test.npz'
        old = calc.digest(x)
        x.write_bytes(x.read_bytes()+b'x')
        self.assertNotEqual(calc.digest(x),old)


class Witness(unittest.TestCase):
    def test_map_sensors(self):
        import replay_memory21 as r
        x = r.sensor_input(np.array([[.4,.3],[0.,0.]]),np.array([3,6]),np.ones((2,3)),
                           np.array([[10.,0.],[0.,0.]]),np.ones((2,6,2)))
        self.assertEqual(x.shape,(2,13))
        EQ(x[:,7:9],0.)
        EQ(x[:,9],[4,0])
        EQ(x[:,10],[80,0])
        np.testing.assert_allclose(x[:,11],8*np.sqrt(2))
        np.testing.assert_allclose(x[:,12],48*np.sqrt(2))

    def test_response_sign(self):
        import replay_memory21 as r
        x = r.sensor_input(np.ones((1,2)),np.array([6]),np.zeros((1,3)),np.full((1,2),-1.))
        self.assertEqual(x.shape,(1,11))
        self.assertAlmostEqual(x[0,9],-2/2.0001)

    def test_silence_low_confidence(self):
        import replay_memory21 as r
        logits = np.array([[9,0,0],[0,9,0],[0,0,9],[0,0,0.]])
        guess,action = r.decode(logits,np.array([2,0,0,1]))
        EQ(guess,[0,1,2,0])
        EQ(action,[3,7,8,-1])

    def test_invalid_units_excluded(self):
        import replay_memory21 as r
        w = {('node_nomap_'+k):a for k,a in dict(a=np.array([[1],[0],[0]]),
                                                   b=np.zeros(1),c=np.ones((1,1)),e=np.zeros(1)).items()}
        contrib = np.zeros((2,6,2))
        contrib[:,2,:] = 0.1
        contrib[:,5,:] = 0.2
        ids = r.locate(w,np.ones((2,2)),np.array([3,6]),contrib)
        EQ(ids,[2,5])

    def test_model_digest(self):
        import replay_memory21 as r
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            fake = folder/'fake.npz'
            fake.write_bytes(b'wrong')
            with self.assertRaises(ValueError):
                r.run(folder,fake)


if __name__=='__main__':
    unittest.main()
