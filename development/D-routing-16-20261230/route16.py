"""D-routing-16. Select one information source with a separate router and action heads."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import t as student

TOL = 1.e-8
POLICIES = ('router','DA','DT','D','A','T')
MODES = ('D','A','T')
MAIN = ('DA','DT','switch')
PRACTICAL = ('D','A','T','shuffle','decline')
TWIN = ((4,5),(1,6),(2,7))


def pre(path,train):
    groups = range(163001,163005) if train else range(163101,163105)
    block = 48 if train else 24
    with np.load(path,allow_pickle=False) as d:
        x,ids = d['x'],d['seeds']
    np.testing.assert_array_equal(ids,[(j,k,j+1000) for j in groups for k in range(block)])
    assert x.shape==(4*block,8,14) and np.isfinite(x).all()
    assert np.isin(x[...,0],(3,6,9,12)).all()
    assert (x[...,:2]==x[:,:1,:2]).all()
    for i,j in TWIN:
        np.testing.assert_array_equal(x[:,i],x[:,j])
    return x,ids


def signals(path,x):
    with np.load(path,allow_pickle=False) as d:
        a,t = d['obs'],d['probe'][:,:,0]
    assert a.shape==(len(x),8,3) and t.shape==(len(x),8,7)
    assert np.isfinite(a).all() and np.isfinite(t).all()
    return x,np.concatenate((x,a),-1),np.concatenate((x,t),-1)


def losses(path,x):
    with np.load(path,allow_pickle=False) as d:
        c,o,m = (d[k][:,:,:3] for k in ('current','old','mac'))
        fees = d['fees'][:,:,:3]
    assert c.shape==o.shape==m.shape==(len(x),8,3,2,6)
    assert fees.shape==(len(x),8,3) and np.all(fees==fees[:,:1])
    assert np.isfinite(c).all() and np.isfinite(o).all() and np.isfinite(m).all()
    assert (c>=0).all() and (o>=0).all() and (m>0).all()
    n = x[...,0]
    u,v = n*(n+6),(n+3)*(n+9)
    np.testing.assert_array_equal(fees,np.stack([0*n,240*u+24000,1360*(u+v)+240*u],-1))
    budget = 6*1200*v[...,None,None,None]+[20000,0,0,0,0,0]
    assert (m<=budget).all()
    y = (.8*c+.2*o+5.e-10*m).mean(-1)
    return dict(loss=y,current=c.mean(-1),old=o.mean(-1),mac=m.mean(-1),fees=fees)


def fit(x,y,seed):
    """Fixed feature map. Fit intercept and all output columns on independent lines."""
    X = x.reshape(-1,x.shape[-1])
    Y = y.reshape(-1,y.shape[-1])
    center,scale = X.mean(0),X.std(0).clip(min=1e-9)
    hidden = np.random.default_rng(seed).normal(0,1/np.sqrt(X.shape[1]),(X.shape[1],32))
    h = np.tanh(((X-center)/scale) @ hidden)
    z = h-h.mean(0)
    coeff = np.linalg.solve(z.T @ z + 8*np.eye(32),z.T @ (Y-Y.mean(0)))
    return dict(center=center,scale=scale,hidden=hidden,coeff=coeff,bias=Y.mean(0)-h.mean(0) @ coeff)


def apply(model,x):
    z = (x-model['center'])/model['scale']
    return np.tanh(z @ model['hidden']) @ model['coeff'] + model['bias']


def choose(gain):
    """0 direct, 1 passive, 2 trial, first maximum on an exact tie."""
    null = np.zeros_like(gain[...,:1])
    full = np.concatenate((null,gain),-1).argmax(-1)
    passive = (gain[...,0]>0).astype(int)
    trial = 2*(gain[...,1]>0).astype(int)
    return np.stack((full,passive,trial))


def select(cost,order):
    return np.take_along_axis(cost,order[...,None],-1)[...,0]


def permute(order,y):
    # Conditional on asking, preserve the number of passive and trial requests within a line.
    mask = order!=0
    n = mask.sum(-1,keepdims=True)
    wt = (order==2).sum(-1,keepdims=True)/np.maximum(1,n)
    conditional = np.where(mask,(1-wt)*y[...,1]+wt*y[...,2],y[...,0])
    # Full shuffle includes decisions that did not pay for any information.
    freq = np.eye(3)[order].mean(-2,keepdims=True)
    all_requests = (freq*y).sum(-1)
    return conditional,all_requests


def estimate(data):
    n = len(data)
    assert data.shape==(n,) and np.isfinite(data).all() and n%4==0
    mu = float(data.mean())
    sd = data.std(ddof=1)/np.sqrt(n) if np.ptp(data)>0 else 0
    w = student.ppf(.975,n-1)*sd
    p = float(2*student.sf(abs(mu)/sd,n-1)) if sd else float(mu==0)
    return dict(mean=mu,low=mu-w,high=mu+w,p=p,by_series=data.reshape(4,-1).mean(1).tolist(),
                paired=data.tolist())


def family(rows):
    prev = 0.
    for i,r in enumerate(sorted(rows.values(),key=lambda z:z['p'])):
        prev = max(prev,min(1.,(len(rows)-i)*r['p']))
        r.update(holm=prev,passed=bool(prev<=.05 and r['low']>0 and
                                      sum(v>0 for v in r['by_series'])>=3))
    return all(r['passed'] for r in rows.values())


def counts(mask,hits):
    available = int(mask.sum())
    selected = int((mask&hits).sum())
    return dict(total=available,correct=selected,lines=int(mask.any(-1).sum()),
                by_series=mask.reshape(4,-1).sum(-1).tolist(),
                rate=selected/available if available else None)


def final_scores(heads,observations):
    return np.stack([apply(m,x)[...,0] for m,x in zip(heads,observations,strict=True)],-1)


def fit_models(path):
    x,ids = pre(path,True)
    obs = signals(path,x)
    y = losses(path,x)['loss']
    targets = y[...,0]-y[...,1]
    heads = [fit(v[:96],targets[:96,:,i:i+1],160701+i) for i,v in enumerate(obs)]
    # Only the second half of the training archive is seen by the router.
    forecast = final_scores(heads,[a[96:] for a in obs])
    actual = select(y[96:],(forecast>0).astype(int))
    gains = actual[...,:1]-actual[...,1:]
    router = fit(x[96:],gains,160704)
    return heads,router,dict(train_ids=ids,router_targets=gains,train_scores=forecast)


def lock_order(test,router):
    x,ids = pre(test,False)
    gains = apply(router,x)
    core = choose(gains)
    order = np.concatenate((core,np.stack([np.full_like(core[0],j) for j in range(3)])))
    for i,j in TWIN:
        np.testing.assert_array_equal(order[...,i],order[...,j])
    return x,dict(test_ids=ids,gains=gains,order=order)


def lock_final(test,x,heads,order):
    pred = final_scores(heads,signals(test,x))
    potential = (pred>0).astype(int)
    decision = select(potential[None],order)
    return dict(pred=pred,potential=potential,decision=decision)


def summarize(order,decision,potential,data):
    faces = {k:select(v,potential) for k,v in data.items() if k!='fees'}
    faces['fees'] = data['fees']
    metrics = {k:select(v[None],order) for k,v in faces.items()}
    y = faces['loss']
    a = order[0]
    free = metrics['loss'][0]
    mix,total = permute(a,y)
    assert (np.abs(permute(a,faces['fees'])[0].sum(-1)-metrics['fees'][0].sum(-1))<1.e-6).all()
    delta = {k:metrics['loss'][i]-free for i,k in enumerate(POLICIES) if i}
    bad = np.all(y[...,1:]>y[...,:1]+TOL,-1)
    delta.update(switch=mix-free,shuffle=total-free,decline=bad*((a==0).astype(float)-.5))
    main,controls = [{k:estimate(delta[k].mean(-1)) for k in keys} for keys in (MAIN,PRACTICAL)]
    good,extra = family(main),family(controls)
    cov = {}
    for j,key in enumerate(MODES):
        strict = np.delete(y,j,axis=-1).min(-1)>y[...,j]+TOL
        cov[key] = counts(strict,a==j)
    mixed = int(((a==1).any(-1)&(a==2).any(-1)).sum())
    enough = {k:q['total']>=16 and q['lines']>=8 for k,q in cov.items()}
    passed = good and mixed>=12 and enough['A'] and enough['T']
    guard = bool(metrics['old'][0].mean()<=1.05*metrics['old'][3].mean())
    practical = passed and extra and guard and enough['D']
    profiles = {}
    for i,k in enumerate(POLICIES):
        profiles[k] = dict(**{name:float(v[i].mean()) for name,v in metrics.items()},
                           routes=np.bincount(order[i].ravel(),minlength=3).tolist(),
                           expanded=int(decision[i].sum()),
                           changed=int((decision[i]!=potential[...,0]).sum()))
    gap = y[...,0]-data['loss'][...,1:,:].min(axis=(-2,-1))
    missed = dict(impossible=int((bad&(gap< -TOL)).sum()),
                  possible=int((bad&(gap>TOL)).sum()),
                  boundary=int((bad&(np.abs(gap)<=TOL)).sum()))
    assert sum(missed.values())==cov['D']['total']
    return dict(primary=bool(passed),practical=bool(practical),main=main,controls=controls,
                guard=guard,mixed=mixed,coverage=cov,enough=enough,policies=profiles,
                decline_diagnosis=missed,policies_order=POLICIES,routes=MODES,
                by_context=[np.bincount(j,minlength=3).tolist() for j in a.T])


def run(root,out):
    out.mkdir(exist_ok=False)
    train,test = root/'train.npz',root/'test.npz'
    heads,router,archive = fit_models(train)
    for i,net in enumerate([*heads,router]):
        archive.update({f'm{i}_{k}':v for k,v in net.items()})
    np.savez_compressed(out/'fit.npz',**archive)
    x,requests = lock_order(test,router)
    np.savez_compressed(out/'requests.npz',**requests)
    print('Requests fixed before loading signals',flush=True)
    choice = lock_final(test,x,heads,requests['order'])
    np.savez_compressed(out/'actions.npz',**choice)
    print('Actions fixed before loading exam outcomes',flush=True)
    data = losses(test,x)
    np.savez_compressed(out/'costs.npz',**data)
    report = summarize(requests['order'],choice['decision'],choice['potential'],data)
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('D-routing-16',report['primary'],report['practical'])


if __name__=='__main__':
    if len(sys.argv)!=3 or not __debug__:
        raise SystemExit('python3 -B route16.py LIFE_RESULTS NEWDIR')
    run(Path(sys.argv[1]),Path(sys.argv[2]))
