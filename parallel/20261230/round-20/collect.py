"""Aggregate four studies. Verify the extra transfer test from its measured outcomes."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import t as student
import noise

ROOT = Path(__file__).resolve().parent
eq = np.testing.assert_array_equal


def close(x,y):
    np.testing.assert_allclose(x,y,atol=2e-14,rtol=1e-10)


def read(p):
    return json.loads(p.read_text())


def supplemental(name):
    result = read(ROOT/'noise/summary.json')[name]
    with np.load(ROOT/'inputs'/(name+'.npz')) as file:
        raw = dict(file)
    seed = 201301 if name=='test' else 201401
    eq(raw['seeds'],[(s,i) for s in range(seed,seed+4) for i in range(32)])
    eta = .35*np.linalg.norm(raw['alarm'],axis=-1,keepdims=True)*np.random.default_rng(seed+5000).normal(size=(128,4,2))
    eq(eta,raw['eta'])
    for tag in ('clean','noisy'):
        with np.load(ROOT/'noise'/(name+'-'+tag+'.npz')) as data:
            d = dict(data)
        for k in ('seeds','cause','target','width'):
            eq(d[k],raw[k])
        eq(d['alarm'],raw['alarm']+(eta if tag=='noisy' else 0))
        loss = raw['loss'].copy()
        if tag=='clean':
            eq(loss[...,8],d['world_loss'])
        loss[...,8] = d['world_loss']
        price = raw['tariff']
        for field,action in [('cost','action'),('forced_cost','forced')]:
            q = d['route'] if action=='action' else np.ones_like(d['route'])
            charge = price[np.arange(128)[:,None,None],np.arange(4)[None,None,:],q]
            expected = np.take_along_axis(loss,d[action],axis=-1)+.00025*(d[action]>0)+charge[...,None]
            eq(expected,d[field])
        info,values = noise.evaluate(d)
        for key,value in info.items():
            if key=='mean_cost':
                close(value,result[tag][key])
            else:
                assert value==result[tag][key]
        mask = d['cause']==0
        eq(mask.sum(axis=1),np.ones((128,4)))
        # Count on the full cube, no flattening across time and history.
        hits = ((d['dnode']==d['target'][:,None,:,None])&mask[...,None]).sum(axis=1)
        eq(hits.sum((0,1)),info['address'][:2])
        close(values['nomap_address'],hits[...,0].mean(1)-hits[...,1].mean(1))
        close(values['angle_address'],hits[...,0].mean(1)-(d['angle']==d['target']).mean(1))
        gain = d['forced_cost'][...,1]-d['forced_cost'][...,0]
        close(values['forced'],(mask*gain).sum((1,2))/4)
    pv = {}
    for k,x in values.items():
        v = result['tests'][k]
        se = x.std(ddof=1)/np.sqrt(128)
        avg = x.mean()
        pv[k] = 2*student.sf(abs(avg)/se,127)
        delta = student.isf(.025,127)*se
        close([v[t] for t in ('mean','low','high','p')],[avg,avg-delta,avg+delta,pv[k]])
        close(x.reshape(4,32).mean(1),v['series'])
    holm = 0.
    for j,k in enumerate(sorted(pv,key=pv.get)):
        holm = min(1.,max(holm,(4-j)*pv[k]))
        v = result['tests'][k]
        close(v['holm'],holm)
        assert v['passed']==(holm<.05 and v['low']>0 and sum(t>0 for t in v['series'])>=3)
    assert result['practical']==all(t['passed'] for t in result['tests'].values())
    assert result['address']==all(result['tests'][t]['passed'] for t in ('nomap_address','angle_address'))
    return result


def summarize(d,s,route,time,depth,control):
    y = d['cause']
    q = d['route'][...,0]
    price = d['tariff'][:,None,:,:]
    candidates = d['qaction']
    by_q = np.take_along_axis(d['loss'],candidates,axis=-1)+.00025*(candidates!=0)+price
    take = lambda x,a: np.take_along_axis(x,a[...,None],axis=-1)[...,0]
    full = take(by_q,q)
    upper = by_q.min(-1)
    close(upper.mean(),route['J']['oracle'])
    close(full.mean(),s['cost']['full'])
    close(full.mean(),route['J']['full'])
    close(by_q[...,1].mean(),depth['groups']['all']['modes']['full']['J'])
    close(by_q[...,1].mean(),route['J']['knockout'])
    paid = int((q>0).sum())
    assert paid==route['counts']['paid']['events']==depth['groups']['voluntary']['events']+sum(s['route'][2:])
    pred = d['prob'][...,0,:].argmax(-1)
    forced = np.where(pred==0,d['node'][...,0]+1,pred+6)
    decline = d['action'][...,0]==0
    assert decline.sum()==s['decline']
    force_j = take(d['loss'],forced)+.00025+take(price,q)
    close(force_j[~decline],full[~decline])
    def effect(mask):
        z = (full-force_j)[mask]
        return dict(n=len(z),helped=int((z>0).sum()),hurt=int((z<0).sum()),gain=float(z.mean()))
    types = ['self','motor','world']
    return dict(cases=y.size,paid=paid,diagnosed=int((pred==y).sum()),correct_actions=s['correct'],
                declines=s['decline'],improved=s['improved'],worse=s['worse'],accuracy=s['accuracy'],
                passive=s['passive'],cost=s['cost'],best_fixed=route['best_fixed'],J=route['J'],
                oracle_gap=float((full-upper).mean()),always_correcting_J=float(force_j.mean()),
                override=effect(decline),override_by_cause={key:effect(decline&(y==i)) for i,key in enumerate(types)},
                memory={k:{m:v['accuracy'] for m,v in time['profile'][k]['modes'].items()}
                        for k in ('repeat','switch','return')},
                location={**{k:v['proposed_correct'] for k,v in depth['groups']['all']['modes'].items()},
                          'angle':control['from_C']['all']['correct']})


def contrast(x):
    delta = student.isf(.025,127)*x.std(ddof=1)/np.sqrt(128)
    return [x.mean(),x.mean()-delta,x.mean()+delta]


def equal_audit(name,life):
    result = read(ROOT/'equal/summary.json')[name]
    with np.load(life/'results'/(name+'.npz')) as d, np.load(ROOT/'equal'/(name+'-budget.npz')) as b:
        row = result['budget']
        a = d['qaction'][...,1:]
        values = np.take_along_axis(d['loss'],a,axis=-1)+.0006+.00025*(a>0)
        close(values,b['fixed'])
        predicted = d['scores'][...,1:]-d['tariff'][:,None,:,1:]
        q = predicted.argmin(-1)
        eq(q+1,b['route'])
        eq(np.bincount(q.ravel(),minlength=3),row['counts'])
        selected = values[(*np.indices(q.shape),q)]
        close(selected,b['chosen'])
        close(selected.mean(),row['J'])
        close(values.mean((0,1,2)),row['fixed_J'])
        gain = values.mean((1,2))-selected.mean((1,2))[...,None]
        close(gain,b['gain'])
        close([contrast(x) for x in gain.T],row['gain'])
    with np.load(ROOT/'inputs'/(name+'.npz')) as d:
        for tag in ('clean','noisy'):
            row = result[tag]
            with np.load(ROOT/'equal'/(name+'-'+tag+'.npz')) as g, np.load(ROOT/'noise'/(name+'-'+tag+'.npz')) as n:
                x = g['prob']
                label = x.argmax(-1)[...,None]
                fix = np.where(x.max(-1)[...,None]<.6,0,np.where(label==0,g['node']+1,label+6))
                eq(fix,g['action'])
                assert (g['node']<d['width'][:,None,None,None]).all() and (g['node']>=0).all()
                loss = d['loss']
                loss[...,8] = n['world_loss']
                cost = np.take_along_axis(loss,fix,axis=-1)+.00025*(fix>0)+d['tariff'][:,None,:,1,None]
                eq(cost,g['cost'])
                close(cost.mean((0,1,2)),row['J'])
                ok = ((g['node']==d['target'][:,None,:,None])&(d['cause']==0)[...,None]).sum((1,2))
                eq(ok.sum(0),row['address'])
                close(contrast((ok[:,1]-ok[:,0])/4),row['address_gain'])
                diff = cost[...,0]-cost[...,1]
                close(contrast(diff.mean((1,2))),row['gain'])
                close(contrast((diff*(d['cause']==0)).sum((1,2))/4),row['gain_self'])
    return result


def collect(roots):
    ids = ('Life-H20','D-routing-20','D-temporal-20','B-depth-20')
    src = [read(p/'results/summary.json') for p in roots]
    studies = {k:s['passed'] for k,s in zip(ids,src,strict=True)}
    flags = {k:[s[n]['primary'] for n in ('test','confirm')] for k,s in zip(ids,src)}
    cohorts = {}
    for name in ('test','confirm'):
        with np.load(roots[0]/'results'/(name+'.npz')) as f:
            cohorts[name] = summarize(dict(f),*[s[name] for s in src],read(roots[3]/'controls/summary.json')[name])
    return dict(passed=all(studies.values()),studies=studies,primary=flags,cohorts=cohorts,
                supplement={name:supplemental(name) for name in cohorts},
                descriptive={name:equal_audit(name,roots[0]) for name in cohorts})


if __name__=='__main__':
    if len(sys.argv)!=5 or not __debug__:
        raise SystemExit('python3 -B collect.py LIFE ROUTING TEMPORAL DEPTH')
    print(json.dumps(collect(list(map(Path,sys.argv[1:]))),indent=2,allow_nan=False))
