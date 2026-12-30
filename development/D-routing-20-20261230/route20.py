"""D-routing-20. Value of selecting the diagnostic, including price and timing."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import t


def paired(gain,series):
    x = np.asarray(gain,dtype=float)
    assert x.ndim==1 and x.shape==series.shape and np.isfinite(x).all()
    n = len(x)
    mean = float(x.mean())
    se = float(x.std(ddof=1)/np.sqrt(n)) if np.ptp(x) else 0.
    half = float(t.ppf(.975,n-1)*se)
    p = float(2*t.sf(abs(mean)/se,n-1)) if se else float(mean==0.)
    return dict(mean=mean,low=mean-half,high=mean+half,p=p,
                series=[float(x[series==s].mean()) for s in np.unique(series)],
                positive=int((x>0).sum()),negative=int((x<0).sum()))


def adjust(entries):
    bound = 0.
    for i,r in enumerate(sorted(entries.values(), key=lambda row:row['p'])):
        bound = min(1.,max(bound,(len(entries)-i)*r['p']))
        r['holm'] = bound
        r['passed'] = bound<=.05 and r['low']>0 and sum(x>0 for x in r['series'])>=3
    return all(r['passed'] for r in entries.values())


def count(mask):
    return dict(events=int(mask.sum()),lines=int(mask.reshape(len(mask),-1).any(axis=1).sum()))


def avg(x,mask):
    return float(x[mask].mean()) if mask.any() else None


def select(values,route):
    return np.take_along_axis(values,route[...,None],axis=-1)[...,0]


def matched(cost,route):
    """Retrospective controls. Fixed number of experiments of each type per line.

    comparison = unconditionally shuffled cost minus observed cost
    timing     = shuffled minus randomizing types within the actual paid slots
    assignment = randomized types within paid slots minus observed cost
    """
    assert cost.ndim==3 and route.shape==cost.shape[:2] and cost.shape[-1]>1
    assert np.issubdtype(route.dtype,np.integer) and np.isfinite(cost).all()
    assert ((route>=0)&(route<cost.shape[-1])).all()
    paid = route!=0
    freq = np.eye(cost.shape[-1])[route].sum(axis=1)
    n = paid.sum(1)
    value = cost[:,:,:1]-cost
    weighted = (value[:,:,1:]*freq[:,None,1:]).sum(-1)/np.maximum(1,n[:,None])
    timing = (paid-paid.mean(1,keepdims=True))*weighted
    assignment = select(value,route)-paid*weighted
    # Structural zeros for lines with fewer than two diagnostic types.
    assignment[(freq[:,1:]>0).sum(1)<=1] = 0.
    randomized = (cost*freq[:,None,:]).sum(-1)/route.shape[1]
    np.testing.assert_allclose(timing+assignment,randomized-select(cost,route),atol=1.e-12)
    return timing,assignment



SETS = dict(test=201101,confirm=201201)
FIXED = ('skip','knockout','reverse','neutral')
PRIMARY = (*FIXED,'random')
PRACTICAL = ('allocation','type','timing')
CAUSE = ('self','motor','world')
eq = np.testing.assert_array_equal


def extract(path,first):
    with np.load(path,allow_pickle=False) as z:
        ids = z['seeds']
        eq(ids,[(s,i) for s in range(first,first+4) for i in range(32)])
        modes = z['modes'].tolist()
        assert len(set(modes))==len(modes)
        f,b = modes.index('full'),modes.index('blind')
        route,act = z['route'][...,f],z['action'][...,f]
        cause,width,tariff = z['cause'],z['width'],z['tariff']
        loss,qa,prob,node,scores = [z[k] for k in ('loss','qaction','qprob','qnode','scores')]
        expected = (128,3,4)
        assert width.shape==(128,) and cause.shape==route.shape==expected
        assert tariff.shape==(128,4,4) and scores.shape==qa.shape==node.shape==expected+(4,)
        assert prob.shape==expected+(4,3) and loss.shape==expected+(9,)
        assert all(np.isfinite(v).all() for v in (tariff,scores,prob,loss))
        assert np.isin(width,[3,6]).all() and (loss>=0).all()
        eq(np.sort(cause,axis=1),np.broadcast_to(np.arange(3)[None,:,None],expected))
        eq(tariff[...,0],0)
        assert (tariff>=0).all() and np.issubdtype(route.dtype,np.integer)
        assert np.issubdtype(qa.dtype,np.integer)
        assert (node>=0).all() and (node<width[:,None,None,None]).all()
        assert (prob>=0).all() and (prob<=1).all()
        np.testing.assert_allclose(prob.sum(-1),1.,rtol=1.e-6,atol=1.e-8)
        cause_hat = prob.argmax(-1)
        repairs = np.where(cause_hat==0,node+1,6+cause_hat)
        eq(qa,np.where(prob.max(-1)>=.6,repairs,0))
        eq(route,scores.argmin(-1))
        eq(act,select(qa,route))
        eq(z['route'][...,b],0)
        eq(z['action'][...,b],qa[...,0])
    mse = np.take_along_axis(loss,qa,axis=3)
    return ids,cause,width,tariff,route,qa,mse,scores


def components(cost,route):
    shape = route.shape
    timing,kind = matched(cost.reshape(-1,4,4),route.reshape(-1,4))
    return timing.reshape(shape),kind.reshape(shape)


def groups(cost,route,qa,mask):
    active = mask & (route>0)
    actual = select(cost,route)
    benefit = cost[...,0]-actual
    candidate = cost[...,0]-cost[...,1:].min(-1)
    return dict(n=count(mask),paid=count(active),beneficial=count(active&(benefit>0)),
                harmful=count(active&(benefit<0)),tie=count(active&(benefit==0)),
                changed=count(mask&(select(qa,route)!=qa[...,0])),
                useful_skip_missed=count(mask&(route==0)&(candidate>0)),
                paid_wrong_type=count(active&(benefit<=0)&(candidate>0)),
                paid_gain=avg(benefit,active),mean_gain=avg(benefit,mask),
                probe_counts=[int((mask&(route==k)).sum()) for k in range(4)],
                regrets=avg(actual-cost.min(-1),mask))


def analyze(ids,cause,width,tariff,route,qa,mse,scores):
    paid = route>0
    mixed = paid.any(2)&(~paid).any(2)
    diverse = (np.eye(4)[route].sum(2)[:,:,1:]>0).sum(2)>1
    counts = dict(paid=count(paid.reshape(128,-1)),skip=count((~paid).reshape(128,-1)),
                  mixed=count(mixed),diverse=count(diverse))
    coverage = all(r['lines']>=12 for r in counts.values())
    repair = .00025*(qa!=0)
    price = np.broadcast_to(tariff[:,None],qa.shape)
    cost = mse+repair+price
    actual = select(cost,route)
    delta = cost-actual[...,None]
    timing,kind = components(cost,route)
    matched_gain = timing+kind
    g = np.concatenate((delta,delta.mean(-1,keepdims=True),
                        np.stack([matched_gain,kind,timing],axis=-1)),axis=-1)
    line = g.mean((1,2))
    main,controls = {},{}
    for k,key in enumerate(PRIMARY+PRACTICAL):
        (main if k<len(PRIMARY) else controls)[key] = paired(line[:,k],ids[:,0])
    primary = adjust(main)
    practical = adjust(controls) and primary and coverage
    parts = np.stack((mse[...,0]-select(mse,route),
                      repair[...,0]-select(repair,route),-select(price,route)),axis=-1)
    np.testing.assert_allclose(parts.sum(-1),g[...,0],atol=1.e-12)
    timing_error,kind_error = components(mse+repair,route)
    timing_price,kind_price = components(price,route)
    np.testing.assert_allclose(timing,timing_error+timing_price,atol=1.e-12)
    np.testing.assert_allclose(kind,kind_error+kind_price,atol=1.e-12)
    no_price = (scores-price).argmin(-1)
    tariff_gain = select(cost,no_price)-actual
    same_paid_random = np.where(paid,delta[...,1:].mean(-1),0.)
    diagnostic = dict(mse_gain=float(parts[...,0].mean()),repair_gain=float(parts[...,1].mean()),
                      price=float(-parts[...,2].mean()),timing_error=float(timing_error.mean()),
                      timing_price=float(timing_price.mean()),type_error=float(kind_error.mean()),
                      type_price=float(kind_price.mean()),uniform_paid_gain=float(same_paid_random.mean()),
                      changed_by_price=count((no_price!=route).reshape(128,-1)),
                      gain_from_pricing=float(tariff_gain.mean()),
                      changes_by_q=[int(((route==k)&(select(qa,route)!=qa[...,0])).sum()) for k in range(4)])
    by_group = {'all':np.ones_like(paid)}
    by_group.update({name:cause==i for i,name in enumerate(CAUSE)})
    by_group.update({str(n):np.broadcast_to(width[:,None,None]==n,cause.shape) for n in (3,6)})
    details = {name:groups(cost,route,qa,mask) for name,mask in by_group.items()}
    J = {name:float(cost[...,k].mean()) for k,name in enumerate(FIXED)}
    best = min(J,key=J.get)
    J.update(full=float(actual.mean()),random=float(cost.mean()),oracle=float(cost.min(-1).mean()))
    report = dict(coverage=coverage,primary=primary,practical=practical,counts=counts,main=main,
                  controls=controls,diagnostic=diagnostic,groups=details,best_fixed=best,J=J)
    data = dict(seeds=ids,cause=cause,width=width,route=route,qaction=qa,tariff=tariff,mse=mse,J=cost,
                actual=actual,gain=g,paired=line,parts=parts,no_price=no_price,tariff_gain=tariff_gain)
    return report,data


def run(root,out):
    summary = dict(contrasts=PRIMARY+PRACTICAL,inputs={})
    data = {}
    for part,first in SETS.items():
        path = root/(part+'.npz')
        summary['inputs'][path.name] = sha256(path.read_bytes()).hexdigest()
        summary[part],values = analyze(*extract(path,first))
        data.update({part+'_'+k:v for k,v in values.items()})
    for key in ('primary','practical'):
        summary[key] = all(summary[k][key] for k in SETS)
    summary['passed'] = summary['practical']
    out.mkdir(exist_ok=False)
    np.savez_compressed(out/'paired.npz',**data)
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print('D-routing-20',summary['primary'],summary['practical'])


if __name__=='__main__':
    if len(sys.argv)!=3 or not __debug__:
        raise SystemExit('python3 -B route20.py LIFE_RESULTS NEW_RESULTS')
    run(*map(Path,sys.argv[1:]))
