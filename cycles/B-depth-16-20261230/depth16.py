"""B-depth-16: marginal value of a second paired probe, conditional on T1."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.stats import t


HORIZONS = np.array([1, 6])
PRICES = np.array([.1, 1., 16.])
EPS = 1.e-5
BASE = 56016001
MODES = ('000-0','010-0','100-0','001-1','111-1','111-0','010-1','100-1')
PRIMARY = ('stop','repeat','permutation')
PRACTICAL = ('fixed','nominal','long','frozen')


def ledger(z,train):
    lines = 48 if train else 24
    first = 163001 if train else 163101
    ids = np.array([(s,i,s+1000) for s in range(first,first+4) for i in range(lines)])
    x = z['x']
    assert x.shape==(len(ids),8,14) and np.isfinite(x).all()
    np.testing.assert_array_equal(z['seeds'],ids)
    np.testing.assert_array_equal(x[:,[1,2,4]],x[:,[6,7,5]])
    n = x[...,0]
    assert np.isin(n,[3,6,9,12]).all() and (n==n[:,:1]).all()
    charge = 1360*(n*(n+6)+(n+3)*(n+9))+240*n*(n+6)
    np.testing.assert_array_equal(z['fees'][...,2],charge)
    np.testing.assert_array_equal(z['fees'][...,4],charge*2)
    return ids,x,charge


def make_inputs(x,probes):
    assert probes.shape==x.shape[:2]+(2,7) and np.isfinite(probes).all()
    one = np.concatenate((x,probes[:,:,0]),axis=-1)
    return one,np.concatenate((one,probes[:,:,1]),axis=-1)


def labels(z,n):
    shape = n,8,5,2,6
    current,old,mac = (z[k] for k in ('current','old','mac'))
    for a in (current,old,mac):
        assert a.shape==shape and np.isfinite(a).all() and np.all(a>=0)
    loss = .8*current+.2*old+mac*5.e-10
    # line, context, depth (T/TT), horizon, action (F/G)
    y = np.stack([loss[:,:,[2,4],:,:h].mean(-1) for h in HORIZONS],axis=-2)
    return y,old[:,:,[2,4],:,-3:].mean(-1)


def offset(charge):
    return charge[:,:,None,None]*(PRICES[:,None]-1.)*5.e-10/HORIZONS


def select(y,act):
    return np.take_along_axis(y,act.astype(int)[...,None],axis=-1)[...,0]


def fit(x,y,seed):
    """Fixed random hidden layer, standardized inputs and centered ridge readout."""
    x = x.reshape(-1,x.shape[-1])
    y = y.reshape(len(x),-1)
    center = x.mean(axis=0)
    scale = x.std(axis=0).clip(min=1.e-9)
    W = np.random.default_rng(seed).normal(0,1/np.sqrt(x.shape[-1]),(x.shape[-1],32))
    z = np.tanh(((x-center)/scale) @ W)
    z0 = z-z.mean(axis=0)
    B = np.linalg.solve(z0.T @ z0 + 10*np.eye(32),z0.T @ (y-y.mean(axis=0)))
    return dict(center=center,scale=scale,W=W,B=B,b=y.mean(axis=0)-z.mean(axis=0) @ B)


def predict(model,x):
    z = np.tanh(((x-model['center'])/model['scale']) @ model['W'])
    return z @ model['B'] + model['b']


def per_line(gains):
    return {k:g.mean(axis=(1,2,3)) for k,g in gains.items()}


def count(arr):
    return int(np.count_nonzero(arr))


def family(lines,keys):
    stats = {}
    for k in keys:
        v = lines[k]
        m = float(v.mean())
        n = len(v)
        se = float(v.std(ddof=1)/np.sqrt(n)) if np.ptp(v) else 0.
        half = float(t.ppf(.975,n-1))*se
        p = float(2*t.sf(abs(m)/se,n-1)) if se else float(m==0.)
        wins = count(v.reshape(4,-1).mean(1)>0)
        stats[k] = dict(mean=m,low=m-half,high=m+half,p=p,positive=count(v>0),wins=wins)
    previous = 0.
    for i,stat in enumerate(sorted(stats.values(),key=lambda z:z['p'])):
        previous = max(previous,min(1.,stat['p']*(len(stats)-i)))
        stat.update(holm=previous,passed=previous<=.05 and stat['low']>0 and stat['wins']>=3)
    return stats


def table(path,rows):
    rows = list(rows)
    with path.open('x',encoding='utf-8',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

def train_models(z):
    ids,x,charge = ledger(z,True)
    obs = make_inputs(x,z['probe'])
    y,_ = labels(z,len(ids))
    models = {}
    out = np.empty((len(x),8,2,2))
    for j in (0,1):
        inputs = obs[j]
        target = y[:,:,j,:,0]-y[:,:,j,:,1]
        for group in range(4):
            keep = ids[:,0]!=163001+group
            assert keep.sum()==144
            w = fit(inputs[keep],target[keep],BASE+j)
            models[f'fold{group}_{j}'] = w
            out[~keep,:,j] = predict(w,inputs[~keep])
        models[f'final{j}'] = fit(inputs,target,BASE+j)
    held = select(y,out>0)
    gain = held[:,:,0]-held[:,:,1]
    models['gate'] = fit(obs[0],gain,BASE+2)
    fixed = (gain[:,:,None]-offset(charge)).mean(axis=(0,1))>0
    return models,dict(ids=ids,held=held,pred=out,gain=gain,fixed=fixed)


def decide(models,x,t1,charge):
    # No T2, trial outcomes or future costs in this decision.
    inputs = np.concatenate((x,t1),axis=-1)
    one = predict(models['final0'],inputs)
    gate = predict(models['gate'],inputs)
    buy = gate[:,:,None]>offset(charge)
    assert np.all(np.diff(buy.astype(int),axis=2)<=0)
    return dict(one=one,gate=gate,buy=buy)


def execute(models,x,probes,decision):
    buy = decision['buy']
    order = buy.any(axis=(2,3))
    first = decision['one']>0
    act = np.broadcast_to(first[:,:,None],buy.shape).copy()
    # Grouping over tariffs only amortizes repeated predictions, never purchases.
    if np.any(order):
        inputs = np.concatenate((x[order],probes[order,0],probes[order,1]),axis=-1)
        after = predict(models['final1'],inputs)>0
        act[order] = np.where(buy[order],after[:,None],first[order,None])
    return act


def evaluate(y,old,charge,buy,one,two,act,fixed):
    t = select(y[:,:,0],one>0)[:,:,None]
    tt = select(y[:,:,1],two>0)[:,:,None]+offset(charge)
    frozen = select(y[:,:,1],one>0)[:,:,None]+offset(charge)
    np.testing.assert_array_equal(act,np.where(buy,two[:,:,None]>0,one[:,:,None]>0))
    gains = t-tt
    extra = frozen-tt
    chosen = np.where(buy,tt,t)
    effects = dict(stop=buy*gains,repeat=(buy.astype(int)-1)*gains,
                   permutation=(buy-buy.mean(axis=1,keepdims=True))*gains,
                   fixed=(buy.astype(int)-fixed)*gains,
                   nominal=(buy.astype(int)-buy[:,:,1:2])*gains,
                   long=(buy.astype(int)-buy[:,:,:,1:2])*gains,
                   frozen=buy*extra)
    a = select(old[:,:,0],one[:,:,-1]>0)
    b = select(old[:,:,1],two[:,:,-1]>0)
    net = float(np.where(buy[:,:,1,1],b,a).mean())
    return effects,gains,extra,chosen,dict(net=net,stop=float(a.mean()),guard=bool(net<=1.05*a.mean()))


def coverage(buy,gains):
    b,g = buy[:,:,1,1],gains[:,:,1,1]
    good = count((g>EPS).any(axis=1))
    harm = count((g< -EPS).any(axis=1))
    mixed = count(b.any(axis=1)&~b.all(axis=1))
    return dict(good_lines=good,harm_lines=harm,mixed_lines=mixed,passed=min(good,harm,mixed)>=12)


def analyze(effects,gains,buy,safety):
    lines = {k:v[:,:,1,1].mean(axis=1) for k,v in effects.items() if k in PRIMARY}
    lines.update(per_line({k:effects[k] for k in PRACTICAL}))
    main = family(lines,PRIMARY)
    extra = family(lines,PRACTICAL)
    size = coverage(buy,gains)
    ok = size['passed'] and all(row['passed'] for row in main.values())
    practical = ok and safety['guard'] and all(row['passed'] for row in extra.values())
    return lines,dict(primary=ok,practical=practical,main=main,controls=extra,
                      old=safety,coverage=size,horizons=HORIZONS.tolist(),tariffs=PRICES.tolist(),
                      contexts=MODES)


def panels(buy,one,two,gains,extra,chosen):
    for pi,p in enumerate(PRICES):
        for hi,h in enumerate(HORIZONS):
            for ci,scenario in enumerate((*MODES,'all')):
                line = np.s_[:,ci:ci+1] if ci<len(MODES) else np.s_[:,:]
                index = (*line,pi,hi)
                b = buy[index]
                g = gains[index]
                e = extra[index]
                acted = chosen[index]
                start,end = [x[line][...,hi]>0 for x in (one,two)]
                yield dict(price=p,horizon=h,context=scenario,n=b.size,
                           orders=count(b),good=count(b&(g>EPS)),bad=count(b&(g< -EPS)),
                           missed=count(~b&(g>EPS)),fg=count(b&~start&end),gf=count(b&start&~end),
                           improved=count(b&(e>1.e-10)),worsened=count(b&(e< -1.e-10)),
                           net=acted.mean(),gain=(b*g).mean(),spent=(b*(g-e)).mean(),
                           revised=(b*e).mean())


def run(root,out):
    if not __debug__:
        raise RuntimeError('Assertions required')
    out.mkdir(exist_ok=False)
    with np.load(root/'train.npz',allow_pickle=False) as z:
        models,archive = train_models(z)
    weights = {k+'_'+key:v for k,m in models.items() for key,v in m.items()}
    np.savez_compressed(out/'models.npz',**weights)
    np.savez_compressed(out/'crossfit.npz',**archive)
    with np.load(root/'test.npz',allow_pickle=False) as z:
        ids,x,charge = ledger(z,False)
        probes = z['probe']
        decision = decide(models,x,probes[:,:,0],charge)
        np.savez_compressed(out/'orders.npz',ids=ids,**decision)
        act = execute(models,x,probes,decision)
        np.savez_compressed(out/'actions.npz',act=act)
        full = make_inputs(x,probes)[1]
        two = predict(models['final1'],full)
        y,old = labels(z,len(x))
    buy = decision['buy']
    one = decision['one']
    result = evaluate(y,old,charge,buy,one,two,act,archive['fixed'])
    effects,gains,extra,chosen,safety = result
    np.savez_compressed(out/'scores.npz',two=two,y=y,gains=gains,extra=extra,chosen=chosen)
    lines,report = analyze(effects,gains,buy,safety)
    report['fixed'] = archive['fixed'].tolist()
    report['inputs'] = {name:hashlib.sha256((root/name).read_bytes()).hexdigest()
                        for name in ('train.npz','test.npz')}
    table(out/'panels.csv',panels(buy,one,two,gains,extra,chosen))
    table(out/'lines.csv', (dict(source=s,line=i,stream=seed,**{k:v[j] for k,v in lines.items()})
                           for j,(s,i,seed) in enumerate(ids)))
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('B-depth-16',report['primary'],report['practical'])


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('life_results',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    run(args.life_results,args.output)
