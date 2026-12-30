"""Technical-only checks. No evaluation seed is used."""
import itertools
from pathlib import Path
import tempfile
import unittest

import numpy as np

import depth10 as d


class TestIntercept(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d.d5.prev.setup()
        cls.core, cls.nets, cls.params, cls.weights = d.load(49001)
        cls.sample = d.draw(950011,11,384,cls.core,cls.nets['split'])
        cls.b = np.array([[.030,-.050,.01],[.012]*3,[0]*3,[.1]*3])
        cls.a = d.decisions(cls.nets,cls.params,cls.sample,cls.b)

    def test_grid(self):
        np.testing.assert_array_equal(np.sort(d.GRID),np.arange(-50,51)/500)
        self.assertEqual(list(d.GRID[:5]),[0.,.002,-.002,.004,-.004])

    def test_prior_source(self):
        self.assertEqual(int(self.weights['key']),49001)
        self.assertFalse(any(m.requires_grad for a in self.nets.values()
                             for layer in a for m in layer.parameters()))

    def test_bracketing_zero_gain(self):
        s = np.array([[-.006,.003,.004],[.015,.002,.001]])
        b,curve = d.fit(s,np.zeros_like(s))
        self.assertFalse(curve.any())
        self.assertFalse(b.any())

    def test_equality_means_stop(self):
        item = {**self.sample,'score':np.zeros_like(self.sample['score'])}
        a = d.decisions(self.nets,self.params,item,self.b)
        self.assertFalse(a[:,:,2].any())
        self.assertFalse(a[:,:,8].any())

    def test_price_specific_threshold(self):
        s = np.tile([.012,0.,.002],(5,1))
        v = np.tile([-1.,1.,-2.],(5,1))
        b,curve = d.fit(s,v)
        np.testing.assert_allclose(b[0],[.012,-.002,.002])
        self.assertTrue(np.all(b[1]==.012))
        np.testing.assert_allclose(curve.max(0),[0,1,0])

    def test_tied_equal_distance(self):
        s = np.tile([-.001,.001],(3,1)).T
        v = np.tile([1.,-1.],(3,1)).T
        b,_ = d.fit(s,v)
        self.assertTrue(np.all(b==.002))

    def test_missing_probe(self):
        with self.assertRaises(AssertionError):
            d.fit(np.ones((1,3)),np.full((1,3),np.nan))

    def test_split_recovery(self):
        data = self.sample
        choices = d9_out(self.nets,self.params,data)
        for k in ('joint','flat','teacher','rule','split','O'):
            np.testing.assert_array_equal(self.a[:,:,d.ARMS.index(k)],choices[:,:,d.d9.ARMS.index(k)])

    def test_probe_uses_observed_only(self):
        chosen = np.tile([1,1,1],(10,1))
        p = np.full((10,4),.42)
        y = np.arange(10)%2
        a = d.probe_advantage(p,y,chosen)
        p[:,2:] = np.nan
        np.testing.assert_array_equal(a,d.probe_advantage(p,y,chosen))

    def test_feedback_equation(self):
        p = np.array([[.5,.9,.2,.96]])
        gain = d.probe_advantage(p,np.array([1]),np.array([[1,2,3]]))
        np.testing.assert_allclose(gain,[.25-np.array([.01,.64,.0016])-d.T*np.array([1,1,2])-.010*60/288])

    def test_labels_do_not_affect_frozen_policies(self):
        other = {**self.sample,'y':1-self.sample['y']}
        actual = d.decisions(self.nets,self.params,other,self.b)
        np.testing.assert_array_equal(self.a,actual)

    def test_hidden_values_do_not_change_first_outputs(self):
        p = self.sample['p'].copy()
        p[:,1:] = 1-p[:,1:]
        actual = d.run_probes(self.nets['split'],self.sample['x'],self.sample['offer'],p)
        for k in ('score','proposal'):
            np.testing.assert_array_equal(self.sample[k],actual[k])

    def test_local_does_not_change_source(self):
        b = self.b.copy()
        b[2:] = -.1
        actual = d.decisions(self.nets,self.params,self.sample,b)
        np.testing.assert_array_equal(self.a[:,:,:8],actual[:,:,:8])

    def test_exact_permutation(self):
        expected = []
        p = self.sample['p']
        y = self.sample['y']
        scores = d.policy_metrics(p,y,self.a)['charged']
        for order in itertools.permutations(range(3)):
            b = self.b.copy()
            b[0] = b[0,list(order)]
            a = d.decisions(self.nets,self.params,self.sample,b)
            expected.append(d.policy_metrics(p,y,a)['charged'][:,:,0])
        np.testing.assert_allclose(np.mean(expected,axis=0),scores[:,:,10:].mean(2))

    def test_upper_threshold_removes_only(self):
        b = self.b.copy()
        b[0] = .1
        after = d.decisions(self.nets,self.params,self.sample,b)[:,:,0]
        self.assertTrue(np.all((after==0)|(after==self.a[:,:,0])))

    def test_tariff_and_compute_billing(self):
        a = np.broadcast_to(np.array([0,1,2,3])[:,None,None],(4,3,len(d.ARMS)))
        m = d.policy_metrics(np.ones((4,4)),np.ones(4),a)
        np.testing.assert_allclose(m['cost'][:,:,0],np.array([0,1,1,2])[:,None]*d.T)
        np.testing.assert_allclose(m['management'][:,0,0],.01*4*np.array([13,28,28,28])/288)
        self.assertFalse(m['management'][:,:,5].any())
        self.assertFalse(m['management'][:,:,7].any())

    def test_reject_overwrite_and_mutation(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name)/'sample.npz'
            d.save_npz(path,dict(x=self.a),False)
            d.save_npz(path,dict(x=self.a),True)
            with self.assertRaises(FileExistsError):
                d.save_npz(path,dict(x=self.a),False)
            with self.assertRaises(AssertionError):
                d.save_npz(path,dict(x=self.a+1),True)


def d9_out(nets,params,sample):
    # The earlier entry point expects other heads even though we compare only those above.
    allnets = {**nets,**{k:nets['flat'] for k in ('full','weighted','direct')}}
    return d.d9.decisions(allnets,params,sample['x'],sample['offer'],sample['p'])[0]


if __name__=='__main__':
    unittest.main()
