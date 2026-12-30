"""Non-scoring paired training and observer checks. Never writes a result file."""
import itertools
import unittest
from unittest.mock import patch

import numpy as np
import torch

import depth9 as d

eq = np.testing.assert_array_equal


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d.d5.prev.setup()
        cls.seed = 949011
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
        w,f = d.d8.penalty_weights(t)
        eq(w.numpy(),np.array([0., .03, .03, 0., 0., .01, .02],dtype='float32'))
        self.assertAlmostEqual(float(f.sum()),float(w.sum()))
        self.assertEqual(len(torch.unique(f[f!=0])),1)
        self.assertTrue(torch.equal(f==0,w==0))
        w0,f0 = d.d8.penalty_weights(torch.tensor([0., .1, -.1]))
        self.assertTrue(torch.equal(w0,f0) and not torch.any(w0))

    def test_penalty_gradient_sign(self):
        t = torch.tensor([-.02,-.04,.01,.03,0.,.04])
        pred = torch.zeros_like(t,requires_grad=True)
        for weight in d.d8.penalty_weights(t):
            gap = d.d8.objective(pred,t,weight)-d.d8.objective(pred,t)
            grad, = torch.autograd.grad(gap,pred)
            np.testing.assert_allclose(grad.numpy(),(-2*t.sign()*weight/len(t)).numpy(),atol=1.e-8)
            self.assertAlmostEqual(float(gap.detach()),float(.04*np.log(2)*weight.mean()))

    def test_penalty_scale_and_symmetry(self):
        t = torch.tensor([-.02,.02,-.001,.001])
        w,f = d.d8.penalty_weights(t)
        for wt in (w,f):
            a = d.d8.objective(t,t,wt)
            b = d.d8.objective(-t,t,wt)-d.d8.objective(-t,t)
            self.assertTrue(a<b)
            self.assertEqual(a,d.d8.objective(-t,-t,wt))
        x = torch.tensor([.01,.026,.008,.001])
        self.assertNotEqual(d.d8.objective(x,t,w),d.d8.objective(x,t,f))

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
            if k.startswith(('weighted_','full_','flat_','joint_','split_')) or k.endswith('_action'):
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


    def test_exact_teacher_decode_and_ties(self):
        raw = torch.tensor(list(itertools.product([-.3,0,.2],repeat=2)))
        for x,y in zip(d.decode(raw.numpy(),False),d.decode(d.targets(raw).numpy(),True)):
            eq(x,y)
        pay,prop = d.decode(d.targets(raw).numpy(),True)
        eq(pay,[False,False,True,False,False,True,True,True,True])
        eq(prop,[1,2,2,1,1,2,1,1,1])

    def test_both_targets_and_continuation(self):
        x,y,k,f = d.observations(self.seed,2,1024)
        rng = d.d5.rng(self.seed,22)
        rng.integers(1,3,size=len(x),dtype=np.int8)
        price = rng.uniform(0,.1,size=len(x))
        p = d.d5.forecast(self.core,x,k,f)
        values = self.mentor[0](d.d5.before(x,p[:,0],k,price)).numpy()
        split = np.column_stack((values.max(1),values[:,0]-values[:,1]))
        for arm,target in [('joint',values),('split',split)]:
            eq(self.z[arm+'_first_target_digest'],d.d5.digest(target))
            active = (abs(target)>0)&(abs(target)<=.03)
            self.assertEqual(self.z[arm+'_first_in_band'],active.sum())
            self.assertAlmostEqual(self.z[arm+'_first_flat_weight'],np.mean(abs(target[active])))
            for a,b in zip(self.models[arm][1].parameters(),self.models['flat'][1].parameters()):
                self.assertTrue(torch.equal(a,b))

    def test_controls_exact_replay(self):
        _,data = d.d8.train(self.core,self.mentor,self.seed,1024,20)
        for k,v in data.items():
            eq(self.z[k],v,strict=True)

    def test_no_hidden_forecasts(self):
        x,p,k,f = [self.z['held_'+name] for name in ('x','p','offer','fresh')]
        nets = dict(self.models,teacher=self.mentor)
        base,u,v,w = d.decisions(nets,self.params,x,k,p)
        changed = d.d5.forecast(self.core,x,k,-f)
        self.assertTrue((changed[:,2] != p[:,2]).any())
        for test in (changed,np.column_stack((p[:,:3],np.full(len(x),np.nan,dtype=p.dtype)))):
            new,r,s,z = d.decisions(nets,self.params,x,k,test)
            eq(u,r)
            eq(v,s)
            eq(base>0,new>0)
            eq(w[:,:,0],z[:,:,0])
            eq(base[:,:,0][u==1],new[:,:,0][u==1])
            eq(base[:,:,8][v==1],new[:,:,8][v==1])
            if np.isnan(test[:,3]).all():
                eq(base,new)
                eq(w,z)
        for j,t in enumerate(d.T):
            for i,arm in [(0,'split'),(8,'joint')]:
                first,second = self.models[arm]
                features = d.d5.before(x,p[:,0],k,t)
                buy,act = d.decode(first(features).numpy(),arm=='split')
                paid = np.flatnonzero(buy)
                observed = p[paid,act[paid]]
                g = d.d5.after(features[paid],p[paid,0],act[paid],observed)
                eq(base[paid,j,i],np.where(second(g).numpy().ravel()>0,3,act[paid]))

    def test_swaps(self):
        for panel,_,_ in d.PANELS:
            a,u,v,z = [self.z[panel+'_'+name] for name in
                       ('choices','proposal','joint_proposal','both_forced')]
            eq(a[:,:,4],np.where(u==1,z[:,:,0],z[:,:,1]))
            eq(a[:,:,14],np.where(a[:,:,8]>0,a[:,:,4],0))
            eq(a[:,:,15],np.where(a[:,:,0]>0,np.where(v==1,z[:,:,0],z[:,:,1]),0))
            for i in [0,1]:
                eq(a[:,:,12+i],np.where(a[:,:,0]>0,z[:,:,i],0))

    def test_cost_and_decomposition(self):
        for row in self.rows:
            entries = {e['arm']:e for e in self.details if e['panel']==row['panel']}
            ref = entries['teacher']
            for arm,e in entries.items():
                self.assertAlmostEqual(e['more_gain']+e['fewer_gain']+e['equal_gain'],e['reward']-ref['reward'])
                self.assertAlmostEqual(e['more_gain'],e['excess_error_gain']-e['excess_cost'])
                self.assertAlmostEqual(e['excess']-e['missing'],e['quota']-ref['quota'])
                self.assertAlmostEqual(e['charged'],e['reward']-e['mac']*.01/288)
            self.assertAlmostEqual(row['split_gain'],entries['split']['reward']-entries['joint']['reward'])
            self.assertAlmostEqual(row['less_excess'],entries['joint']['excess']-entries['split']['excess'])

    def test_budget_against_exhaustive(self):
        n = 5
        choices = self.z['held_choices'][:n].copy()
        choices[:,:,0] = np.array([0,1,2,3,3])[:,None]
        prop,p,y = [self.z['held_'+k][:n] for k in ('proposal','p','y')]
        row,extra = d.summarize(self.seed,'held',y,p,choices,prop,self.z['held_both_forced'][:n])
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
