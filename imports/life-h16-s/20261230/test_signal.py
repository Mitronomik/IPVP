"""Life-H16-S unit tests. Only synthetic examples and previously published Life-H16."""
import unittest

import numpy as np
import signal16 as s


OLD = s.BASE
PARENT = [-5,-4,-2,-1]
HIDDEN = list(range(-7,0))


def model(n,bias):
    rng = np.random.default_rng(n)
    return dict(center=rng.normal(size=n),scale=rng.uniform(.25,2,size=n),
                hidden=rng.normal(scale=.25,size=(n,48)),
                w=np.zeros((n+48,len(bias))),b=np.asarray(bias,float))


def old_models():
    with np.load(OLD/'results'/'models.npz',allow_pickle=False) as m:
        return [{k:m[f'{i}_{k}'] for k in ('center','scale','hidden','w','b')} for i in range(8)]


def independent_fit(m,raw,y,hidden):
    # Exclude columns altogether, then reinsert their zero coefficients.
    n = len(m['center'])
    keep = np.ones(n,bool)
    keep[hidden] = False
    x = ((raw.reshape(-1,n)-m['center'])/m['scale'])[:,keep]
    a = np.column_stack((x,np.tanh(x @ m['hidden'][keep]),np.ones(len(x))))
    penalty = np.sqrt(8)*np.eye(a.shape[1])[:-1]
    out = np.linalg.lstsq(np.vstack((a,penalty)),
                          np.r_[y.ravel(),np.zeros(len(penalty))],rcond=None)[0]
    w = np.zeros(n+48)
    w[np.r_[keep,np.ones(48,bool)]] = out[:-1]
    return w,out[-1]


class Features(unittest.TestCase):
    def setUp(self):
        self.m = model(21,[0])
        rng = np.random.default_rng(16)
        self.z = rng.normal(size=(96,8,21))
        self.y = rng.normal(size=(96,8))

    def test_mask_is_after_scaling_and_before_both_paths(self):
        before = self.z.copy()
        for excluded in [PARENT,HIDDEN]:
            x = (before-self.m['center'])/self.m['scale']
            x[...,excluded] = 0.
            expected = np.concatenate((x,np.tanh(x @ self.m['hidden'])),axis=-1)
            np.testing.assert_allclose(s.features(self.m,self.z,excluded),expected,rtol=0,atol=1.e-13)
        np.testing.assert_array_equal(self.z,before)

    def test_hidden_coordinates_cannot_affect_fit_or_prediction(self):
        for mask in [PARENT,HIDDEN]:
            altered = self.z.copy()
            altered[...,mask] += 1.e5
            np.testing.assert_array_equal(s.features(self.m,self.z,mask),s.features(self.m,altered,mask))
            for a,b in zip(s.refit(self.m,self.z,self.y,mask),
                           s.refit(self.m,altered,self.y,mask),strict=True):
                np.testing.assert_array_equal(a,b)

    def test_parent_retains_three_inputs(self):
        for coordinate in [0,1,4]:
            z = self.z.copy()
            z[...,coordinate-7] += 1.
            self.assertFalse(np.array_equal(s.features(self.m,self.z,PARENT),s.features(self.m,z,PARENT)))
            np.testing.assert_array_equal(s.features(self.m,self.z,HIDDEN),s.features(self.m,z,HIDDEN))

    def test_refit_against_rectangular_least_squares(self):
        for mask in [PARENT,HIDDEN]:
            w,b = s.refit(self.m,self.z,self.y,mask)
            weights,bias = independent_fit(self.m,self.z,self.y,mask)
            np.testing.assert_allclose(np.ravel(w),weights,atol=1.e-11,rtol=0)
            np.testing.assert_allclose(np.ravel(b),[bias],atol=1.e-11,rtol=0)

    def test_intercept_unpenalized(self):
        w,b = s.refit(self.m,self.z,np.full_like(self.y,.375),HIDDEN)
        np.testing.assert_allclose(w,0.,atol=1.e-14)
        np.testing.assert_allclose(b,.375,rtol=0,atol=1.e-14)


class Queries(unittest.TestCase):
    def calls(self,request,after_a):
        models = [model(n,[0]) for n in [14,17,21,24,28,17,21,14]]
        models[7] = model(14,request)
        models[5] = model(17,[after_a])
        # A non-truncated H16 policy would request a second trial.
        models[6] = model(21,[1.,2.])
        asked = []
        def ask(key):
            self.assertNotIn(key,asked)
            asked.append(key)
            return {'A':np.arange(3.),'T1':np.arange(7.)}[key]
        start,gate,obs,trial = s.query(models,np.zeros(14),ask)
        self.assertEqual(len(gate),3)
        np.testing.assert_array_equal(gate[:2],request)
        if 'A' in asked:
            np.testing.assert_array_equal(obs,np.arange(3.))
            self.assertEqual(gate[2],after_a)
        else:
            self.assertIsNone(obs)
        if 'T1' in asked:
            np.testing.assert_array_equal(trial,np.arange(7.))
        else:
            self.assertIsNone(trial)
        return start,asked

    def test_no_probe_on_tie_or_negative_gain(self):
        for values in [[0.,0.],[-1.,-.1]]:
            self.assertEqual(self.calls(values,3.),(0,[]))

    def test_observe_on_positive_tie_stop_if_follow_is_zero(self):
        self.assertEqual(self.calls([1.,1.],0.),(1,['A']))

    def test_trial_after_observation(self):
        self.assertEqual(self.calls([2.,1.],.01),(1,['A','T1']))

    def test_trial_ends_query_sequence(self):
        self.assertEqual(self.calls([0.,1.],2.),(2,['T1']))


class OldLife16(unittest.TestCase):
    def test_query_matches_old_prefix_only(self):
        models = old_models()
        with np.load(OLD/'results'/'test.npz',allow_pickle=False) as record:
            x,a,t,trace = (record[k] for k in ('x','obs','probe','trace'))
        for i,j in np.ndindex(x.shape[:2]):
            asked = []
            def ask(key):
                asked.append(key)
                return {'A':a[i,j],'T1':t[i,j,0]}[key]
            start,gate,obs,trial = s.query(models,x[i,j],ask)
            original = trace[i,j]
            self.assertEqual(start,original[0])
            expected = {0:[],1:['A'],2:['T1']}[start]
            if start==1 and original[1]==3:
                expected.append('T1')
            self.assertEqual(asked,expected)
            self.assertEqual(obs is not None,'A' in expected)
            self.assertEqual(trial is not None,'T1' in expected)
            k = 3 if start==1 else 2
            np.testing.assert_allclose(gate[:k],original[3:3+k],atol=1.e-13,rtol=0)

    def test_controls_fixed_inputs_and_charged_targets(self):
        models = old_models()
        with np.load(OLD/'results'/'train.npz',allow_pickle=False) as archive:
            data = dict(archive)
        original = [{k:v.copy() for k,v in m.items()} for m in models]
        out = s.controls(models,data)
        loss = (.8*data['current']+.2*data['old']+5.e-10*data['mac']).mean(-1)
        for stage in [2,3]:
            bits = [data['x']]
            if stage==3:
                bits.append(data['obs'])
            bits.append(data['probe'][:,:,0])
            raw = np.concatenate(bits,-1)[:96]
            y = loss[:96,:,stage,0]-loss[:96,:,stage,1]
            for label,mask in [('parent',PARENT),('hidden',HIDDEN)]:
                w,b = independent_fit(original[stage],raw,y,mask)
                np.testing.assert_allclose(out[f'{label}_{stage}_w'].ravel(),w,atol=1.e-11,rtol=0)
                np.testing.assert_allclose(np.ravel(out[f'{label}_{stage}_b']),[b],atol=1.e-11,rtol=0)
        for old,new in zip(original,models,strict=True):
            for key in old:
                np.testing.assert_array_equal(old[key],new[key])
        # Later training groups, the uncharged stage and T2 are never fit targets.
        data['current'][96:] += np.arange(2)[:,None]
        data['current'][:,:,:2] += np.arange(2)[:,None]
        data['probe'][:,:,1] += 1000.
        revised = s.controls(models,data)
        for key in out:
            np.testing.assert_array_equal(out[key],revised[key])


class Outputs(unittest.TestCase):
    def setUp(self):
        self.models = old_models()
        with np.load(OLD/'results'/'train.npz',allow_pickle=False) as record:
            self.heads = s.controls(self.models,dict(record))

    def test_correct_stages_and_early_stop_is_blind(self):
        x = np.arange(14.)
        t = np.arange(7.)
        for obs in [None,np.ones(3)]:
            k = 0 if obs is None else 1
            base = x if k==0 else np.r_[x,obs]
            scores = s.outputs(self.models,self.heads,x,obs,t)
            self.assertEqual(scores.shape,(4,))
            for col,stage,z in [(0,k+2,np.r_[base,t]),(3,k,base)]:
                m = self.models[stage]
                norm = (z-m['center'])/m['scale']
                raw = np.r_[norm,np.tanh(norm @ m['hidden'])]
                expected = float((m['w'].T @ raw + m['b'])[0])
                self.assertAlmostEqual(scores[col],expected,places=11)
            for mask,stable in [(PARENT,[1,2,3]),(HIDDEN,[2,3])]:
                changed = t.copy()
                changed[mask] += 1.e3
                new = s.outputs(self.models,self.heads,x,obs,changed)
                np.testing.assert_array_equal(new[stable],scores[stable])

    def test_masked_scores_use_their_own_heads(self):
        heads = {k:np.zeros_like(v) for k,v in self.heads.items()}
        for number,key in enumerate(('parent','hidden')):
            for stage in [2,3]:
                heads[f'{key}_{stage}_b'] += 10*number+stage
        for obs,stage in [(None,2),(np.zeros(3),3)]:
            scores = s.outputs(self.models,heads,np.zeros(14),obs,np.zeros(7))
            np.testing.assert_array_equal(scores[1:3],[stage,10+stage])


def example(n=48,lines=24,changed=8):
    # Synthetic paired outcomes only. No Life-H16-S source generation.
    selected = np.zeros((256,8,2),int)
    scores = np.zeros((256,8,4))
    ledger = np.zeros((256,8,2,2,6,4))
    for k in range(n):
        i,j = k%lines,k//lines
        selected[i,j] = (1+(k%2),1)
        scores[i,j] = [0.,float(k<changed),1.,0.]
        ledger[i,j,1,1,:,0] = 1.25
        ledger[i,j,0,0,:,1] = 2.5
    return dict(selected=selected,scores=scores,ledger=ledger)


class Statistics(unittest.TestCase):
    def test_exact_coverage_thresholds(self):
        d = s.analyze(example())
        self.assertTrue(d['coverage'])
        self.assertEqual(d['after_A'],24)
        self.assertEqual(d['growth'],[0,8,48,0])
        for arg in [dict(n=47),dict(lines=23),dict(changed=7)]:
            r = s.analyze(example(**arg))
            self.assertFalse(r['coverage'])
            self.assertFalse(r['primary'])
            self.assertFalse(r['practical'])

    def test_denominator_includes_unqueried_histories(self):
        r = s.analyze(example())
        rows = r['contrasts']
        self.assertEqual(rows['parent']['mean'],8/(256*8))
        self.assertEqual(rows['hidden']['mean'],48/(256*8))
        self.assertEqual(rows['stop']['mean'],24/(256*8))
        self.assertEqual(rows['parent']['changed'],8)
        self.assertEqual(rows['stop']['changed'],0)
        self.assertEqual(rows['stop']['wins'],48)
        self.assertFalse(rows['hidden']['passed'])  # Only one series gained.
        self.assertFalse(r['primary'])

    def test_no_outcomes_allowed_before_a_request(self):
        d = example()
        d['ledger'][-1,-1,0,0,0,0] = 1.
        with self.assertRaises(AssertionError):
            s.analyze(d)

    def test_no_trials(self):
        r = s.analyze(example(0))
        self.assertEqual(r['n'],0)
        self.assertEqual(r['lines'],0)
        self.assertFalse(r['primary'])
        for row in r['contrasts'].values():
            self.assertEqual(row['p'],1.)
            self.assertEqual(row['mean'],0.)

    def test_practical_depends_on_stop_at_equal_decision(self):
        d = example(256,256,256)
        r = s.analyze(d)
        self.assertTrue(r['primary'])
        self.assertTrue(r['practical'])
        for row in r['contrasts'].values():
            self.assertEqual(row['p'],0.)
        d['ledger'][:,:,0] = 0.
        r = s.analyze(d)
        self.assertTrue(r['primary'])
        self.assertFalse(r['practical'])

    def test_cost_sign_and_per_line_pairing(self):
        from scipy.stats import ttest_1samp
        d = example(256,256,256)
        rng = np.random.default_rng(2026)
        gap = rng.normal(.16,1.,256)
        d['ledger'][:,0,1,1,:,0] = 0.
        d['ledger'][:,0,1,0,:,2] = 1.e6
        d['ledger'][:,0,1,1,:,2] = (1.e6+2.e5*gap[:,None])
        d['scores'][::3,0,1] = 0.
        results = s.analyze(d)['contrasts']
        p = {}
        for label in ('parent','hidden'):
            ref = gap*1.e-4/8
            if label=='parent':
                ref[::3] = 0.
            p[label] = ttest_1samp(ref,0.).pvalue
            r = results[label]
            self.assertAlmostEqual(r['mean'],ref.mean(),places=15)
            self.assertAlmostEqual(r['p'],p[label],places=11)
            self.assertEqual(r['wins'],int((ref>0).sum()))
            self.assertEqual(r['losses'],int((ref<0).sum()))
        for label in p:
            corrected = min(1.,max(2*min(p.values()),p[label]))
            self.assertAlmostEqual(results[label]['adjusted'],corrected,places=11)
        self.assertEqual(results['stop']['adjusted'],results['stop']['p'])


if __name__=='__main__':
    unittest.main()
