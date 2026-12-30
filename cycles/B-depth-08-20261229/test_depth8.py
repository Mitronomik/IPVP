"""Non-scoring paired training and observer checks. Never writes a result file."""
import itertools
import unittest
from unittest.mock import patch

import numpy as np
import torch

import depth8 as d

eq = np.testing.assert_array_equal


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d.d5.prev.setup()
        cls.seed = 948011
        cls.rows, cls.details, cls.z = d.line(cls.seed, small=True)
        cls.core, _ = d.d4.load_core(41001)
        cls.mentor, cls.params, _ = d.d6.teacher(45001)
        cls.models = {a:d.d6.restore(cls.z, a+'_', 4) for a in d.TRAIN}

    def test_support_and_balances(self):
        for stage, counts in [(1,[0,1,3,7]),(2,[0,1,3,7]),(11,[0,1,3,7]),
                              (12,[0,2,4,6]),(13,[2,4,5,6])]:
            x,y,k,f = d.observations(self.seed, stage, 1024)
            eq(np.unique(x[:,:4]),counts)
            self.assertTrue((abs(x[:,4:8]) <= x[:,:4]).all())
            self.assertTrue(((x[:,4:8]-x[:,:4])%2 == 0).all())
            self.assertTrue(np.all(abs(f) == 1))

    def test_equal_init_and_previous_control(self):
        models,_ = d.train(self.core,self.mentor,self.seed,128,0)
        for pair in models.values():
            self.assertEqual(sum(p.numel() for m in pair for p in m.parameters()),123)
            for x,y in zip(pair,models['weighted']):
                for a,b in zip(x.parameters(),y.parameters()):
                    self.assertTrue(torch.equal(a,b))
        old,_ = d.d6.train(self.core,self.mentor,self.seed,1024,20)
        for arm,pair in zip(('full','direct'),old):
            for x,y in zip(self.models[arm],pair):
                for a,b in zip(x.parameters(),y.parameters()):
                    self.assertTrue(torch.equal(a,b))

    def test_counter_weights_get_gradients(self):
        start,_ = d.train(self.core,self.mentor,self.seed,128,0)
        for arm in d.TRAIN:
            for a,b in zip(start[arm],self.models[arm]):
                self.assertFalse(torch.equal(a[0].weight[:,:4],b[0].weight[:,:4]))

    def test_band_edges_and_magnitude(self):
        t = torch.tensor([0., .03, -.03, .04, -.04, -.01, .02])
        w,f = d.penalty_weights(t)
        eq(w.numpy(),np.array([0., .03, .03, 0., 0., .01, .02],dtype='float32'))
        self.assertAlmostEqual(float(f.sum()),float(w.sum()))
        self.assertEqual(len(torch.unique(f[f!=0])),1)
        self.assertTrue(torch.equal(f==0,w==0))
        w0,f0 = d.penalty_weights(torch.tensor([0., .1, -.1]))
        self.assertTrue(torch.equal(w0,f0) and not torch.any(w0))

    def test_penalty_gradient_sign(self):
        t = torch.tensor([-.02,-.04,.01,.03,0.,.04])
        pred = torch.zeros_like(t,requires_grad=True)
        for weight in d.penalty_weights(t):
            gap = d.objective(pred,t,weight)-d.objective(pred,t)
            grad, = torch.autograd.grad(gap,pred)
            np.testing.assert_allclose(grad.numpy(),(-2*t.sign()*weight/len(t)).numpy(),atol=1.e-8)
            self.assertAlmostEqual(float(gap.detach()),float(.04*np.log(2)*weight.mean()))

    def test_penalty_scale_and_symmetry(self):
        t = torch.tensor([-.02,.02,-.001,.001])
        w,f = d.penalty_weights(t)
        for wt in (w,f):
            a = d.objective(t,t,wt)
            b = d.objective(-t,t,wt)-d.objective(-t,t)
            self.assertTrue(a<b)
            self.assertEqual(a,d.objective(-t,-t,wt))
        x = torch.tensor([.01,.026,.008,.001])
        self.assertNotEqual(d.objective(x,t,w),d.objective(x,t,f))

    def test_training_targets_and_loss(self):
        for name in ('second','first'):
            for arm in ('weighted','flat'):
                self.assertEqual(self.z[arm+'_'+name+'_target_digest'],self.z['full_'+name+'_target_digest'])
                self.assertFalse(np.array_equal(self.z[arm+'_'+name+'_loss'],self.z['full_'+name+'_loss']))
            self.assertGreater(self.z[name+'_in_band'],0)
            self.assertLess(float(self.z[name+'_flat_weight']),.03)

    def test_logged_actions_and_labels(self):
        _,a = d.train(self.core,self.mentor,self.seed,512,16)
        value = d.d5.value
        with patch.object(d.d5,'value',lambda p,y,t:value(p,1-y,t)):
            _,b = d.train(self.core,self.mentor,self.seed,512,16)
        for k in a:
            if k.startswith(('weighted_','full_','flat_')) or k.endswith('_action'):
                eq(a[k],b[k],strict=True)
        for k in ('direct',):
            self.assertFalse(np.array_equal(a[k+'_first_loss'],b[k+'_first_loss']))

    def test_teacher_cannot_change_direct(self):
        mentor,_,_ = d.d6.teacher(45001)
        _,a = d.train(self.core,mentor,self.seed,512,16)
        for m in mentor:
            m[2].bias.add_(1)
        _,b = d.train(self.core,mentor,self.seed,512,16)
        for k in a:
            if k.startswith('direct_') or k.endswith('_action'):
                eq(a[k],b[k],strict=True)
        for k in ('full','weighted','flat'):
            self.assertFalse(np.array_equal(a[k+'_second_loss'],b[k+'_second_loss']))

    def test_no_hidden_forecasts(self):
        x,p,k,f = [self.z['held_'+name] for name in ('x','p','offer','fresh')]
        updated = d.d5.forecast(self.core,x,k,-f)
        self.assertTrue((updated[:,2] != p[:,2]).any())
        for arm,nets in self.models.items():
            features = x
            for t in d.T:
                a,op = d.d5.choose(*nets,features,p,k,t)
                b,alt = d.d5.choose(*nets,features,updated,k,t)
                eq(op,alt)
                eq(a[:,3],b[:,3])
                eq(a[op==1],b[op==1])
                censored = p.copy()
                censored[:,3] = np.nan
                censored[np.arange(len(x)),3-op] = np.nan
                c,other = d.d5.choose(*nets,features,censored,k,t)
                eq(a,c)
                eq(op,other)

    def test_cost_and_decomposition(self):
        for row in self.rows:
            entries = {e['arm']:e for e in self.details if e['panel']==row['panel']}
            ref = entries['teacher']
            for arm,e in entries.items():
                self.assertAlmostEqual(e['more_gain']+e['fewer_gain']+e['equal_gain'],e['reward']-ref['reward'])
                self.assertAlmostEqual(e['more_gain'],e['excess_error_gain']-e['excess_cost'])
                self.assertAlmostEqual(e['excess']-e['missing'],e['quota']-ref['quota'])
                self.assertAlmostEqual(e['charged'],e['reward']-e['mac']*.01/288)
            self.assertAlmostEqual(row['weighted_gain'],entries['weighted']['reward']-entries['full']['reward'])
            self.assertAlmostEqual(row['less_excess'],entries['full']['excess']-entries['weighted']['excess'])

    def test_budget_against_exhaustive(self):
        n = 5
        choices = self.z['held_choices'][:n].copy()
        choices[:,:,0] = np.array([0,1,2,3,3])[:,None]
        prop,p,y = [self.z['held_'+k][:n] for k in ('proposal','p','y')]
        row,extra = d.summarize(self.seed,'held',y,p,choices,prop)
        values = []
        for j,t in enumerate(d.T):
            u = d.d5.value(p,y,t)
            for q in itertools.permutations([0,1,1,2,2]):
                a = np.where(np.array(q)==2,3,prop[:,j]*q)
                values.append(u[np.arange(n),a].mean())
        self.assertAlmostEqual(extra[0]['reward']-row['vs_random'],np.mean(values),places=13)

    def test_fresh_replay(self):
        a,b,z = d.line(self.seed,small=True)
        self.assertEqual(a,self.rows)
        self.assertEqual(b,self.details)
        for k,v in z.items():
            eq(v,self.z[k],strict=True)


if __name__ == '__main__':
    unittest.main()
