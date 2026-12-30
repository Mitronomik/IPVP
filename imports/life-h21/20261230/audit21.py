"""Independently recover the five registered comparisons and one-step ledgers."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import ttest_1samp

eq = np.testing.assert_array_equal


def close(x,y):
    np.testing.assert_allclose(x,y,rtol=1.e-10,atol=2.e-14)


def inspect(d):
    route,action,bill = (d[k][...,0] for k in ('route','action','J'))
    assert route.shape==(128,3,48)
    old = np.zeros_like(action)
    old[:,:,1:] = action[:,:,:-1]
    proposal = d['proposal']
    candidates = np.where(proposal<0,old[...,None],proposal)
    a = np.arange(128)[:,None,None,None]
    t = np.arange(48)[None,None,:,None]
    cost = d['loss'][a,t,candidates]+.0006*(np.arange(5)>1)+.00025*(candidates!=old[...,None])
    ix = (*np.indices(action.shape),route)
    eq(candidates[ix],action)
    close(cost[ix],bill)
    left = np.full(route.shape,16)
    left[:,:,1:] -= np.cumsum(route[:,:,:-1]>=2,axis=2)
    assert (left>=0).all() and ((route>=2).sum(2)<=16).all()
    mask = np.ones(cost.shape,dtype=bool)
    mask[:,:,0,1] = False
    mask[...,2:] = (left>0)[...,None]
    eq(np.where(mask,d['scores'],np.inf).argmin(-1),route)
    eq(d['scores'][...,0],0.)
    return old,cost,mask


def audit(d,s,constant):
    old,cost,mask = inspect(d)
    j = d['J'].mean((1,2))
    names = d['modes'].tolist()
    for i,k in enumerate(names):
        close(s['J'][k],j[:,i].mean())
    eq(s['counts'],np.bincount(d['route'][...,0].ravel(),minlength=5))
    actual = d['J'][...,0]-cost[...,0]
    change = old!=d['action'][...,0]
    assert s['changes']==change.sum() and s['helped']==(change&(actual<0)).sum() and s['hurt']==(change&(actual>0)).sum()
    close(s['mean_actual'],actual.mean())
    close(s['mean_predicted'],d['scores'][(*np.indices(old.shape),d['route'][...,0])].mean())
    close(s['local_best'],np.where(mask,cost,np.inf).min(-1).mean())
    err = cost[...,1:]-cost[...,:1]
    def mse(value):
        m = mask[...,1:]
        return np.array([((err-value)[i][m[i]]**2).mean() for i in range(len(err))])
    learned,flat = mse(d['scores'][...,1:]),mse(constant)
    close([learned.mean(),flat.mean()],[s['forecast'],s['constant']])
    tests = {k:j[:,names.index(k)]-j[:,0] for k in ('always','never','clock','hold')}
    tests['forecast'] = flat-learned
    probs = {}
    for key,v in tests.items():
        result = ttest_1samp(v,0.)
        ci = result.confidence_interval()
        r = s['tests'][key]
        probs[key] = result.pvalue
        close([r[k] for k in ('mean','low','high','p')],[v.mean(),ci.low,ci.high,result.pvalue])
        close(r['series'],[z.mean() for z in np.split(v,4)])
        eq(r['positive'],int((v>0).sum()))
    prev = 0
    passed = {}
    for rank,k in enumerate(sorted(probs,key=probs.get)):
        r = s['tests'][k]
        prev = min(1.,max(prev,(5-rank)*probs[k]))
        close(prev,r['holm'])
        passed[k] = prev<=.05 and r['low']>0 and sum(x>0 for x in r['series'])>=3
        assert r['passed']==passed[k]
    assert s['primary']==all(passed[k] for k in ('always','never','hold'))
    assert s['practical']==all(passed.values())


def run(root):
    with np.load(root/'train.npz') as tr,np.load(root/'models.npz') as model:
        eq(tr['seeds'],[(s,i) for a,n in [(200901,160),(201001,48)] for s in range(a,a+4) for i in range(n)])
        assert np.all((tr['step']>=0)&(tr['step']<4))
        for k in ('explore','mix'):
            assert (tr[k+'_route']>=2).sum(2).max()<=16
        for k in ('initial','final'):
            x = model[k+'_trace']
            assert x.shape==(130,) and np.isfinite(x).all()
        avg = model['mean']
    report = json.loads((root/'summary.json').read_text())
    for name in ('test','confirm'):
        with np.load(root/(name+'.npz')) as file:
            audit(dict(file),report[name],avg)
        print(name,'18432 choices, outcomes, feasible sets, forecast errors, CIs and verdicts OK')
    assert report['passed']==all(report[k]['practical'] for k in ('test','confirm'))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    run(Path(sys.argv[1]))
