"""D-routing-15. Four readout pairs trained on Life-H15 development lines."""
from pathlib import Path
import sys
import json
import numpy as np
from scipy.stats import t as student

ACTIONS = ('learn','memory','experience','grow')
POLICIES = ('gain','freq','narrow','fixed_width','learn','fixed','linear')
MAIN = ('decline','take','freq','narrow','fixed_width','shuffle')
PRACTICAL = ('learn','fixed','linear')
TOL = 1.e-10
RATE = 5.e-10
WIDTH = 32
RIDGE = 8.
SEEDS = np.arange(150701,150705)


def inputs(path,n):
    with np.load(path,allow_pickle=False) as d:
        x = d['x']
        seeds = d['seeds']
    assert seeds.shape==(n,3) and np.unique(seeds,axis=0).shape==(n,3)
    assert x.shape==(n,5,14) and x.dtype==np.float64 and np.isfinite(x).all()
    np.testing.assert_array_equal(x[:,1],x[:,4])
    assert np.isin(x[...,0],(3,6,9,12)).all()
    assert (x[...,0]==x[:,:1,0]).all()
    return x,seeds


def targets(path,n):
    with np.load(path,allow_pickle=False) as d:
        arrays = [d[k] for k in ('current','old','mac')]
    for a in arrays:
        assert a.shape==(n,5,4,6) and np.isfinite(a).all() and (a>=0).all()
    cur,old,mac = [a.mean(axis=-1) for a in arrays]
    assert (mac>0).all() and (mac==mac[:,:1]).all()
    assert np.max(arrays[2]+np.array([10000,0,0,0,0,0]))<=3400000
    mac += 10000/6
    return .8*cur+.2*old+RATE*mac,cur,old,mac


def standardize(train):
    return train.mean(axis=0),train.std(axis=0).clip(min=1e-9)


def solve(x,target):
    # Penalise weights but not intercept. Number of training examples may
    # differ from the hidden width; the ridge system stays positive definite.
    mu = x.mean(axis=0)
    z = x-mu
    coef = np.linalg.solve(z.T @ z + RIDGE*np.eye(z.shape[1]),z.T @ (target-target.mean(axis=0)))
    return np.vstack([coef,target.mean(axis=0)-mu @ coef])


def apply(x,beta):
    return x @ beta[:-1] + beta[-1]


def fit(x,y,seed):
    # No held-out rows. One frozen feature map, two independent readouts.
    mu,sigma = standardize(x)
    z = (x-mu)/sigma
    w = np.random.default_rng(seed).normal(0,1/np.sqrt(z.shape[1]),(z.shape[1],WIDTH))
    hidden = np.tanh(z @ w)
    target = y[:,0:1]-y
    winners = np.eye(4)[np.argmin(y,axis=1)]
    return dict(center=mu,scale=sigma,w=w,gain=solve(hidden,target),
                freq=solve(hidden,winners),linear=solve(z,target),
                fixed=np.argmin(y.mean(axis=0)),extra=1+np.argmin(y[:,1:].mean(axis=0)))


def predict(net,x):
    z = (x-net['center'])/net['scale']
    h = np.tanh(z @ net['w'])
    return apply(h,net['gain']),apply(h,net['freq']),apply(z,net['linear'])


def actions(gain,freq,linear,extra,fixed):
    assert (gain[...,0]==0).all()
    assert gain.shape==freq.shape==linear.shape and gain.shape[-1]==4
    narrow = np.where(gain[...,extra]>0,extra,0)
    return np.stack([gain.argmax(-1),freq.argmax(-1),narrow,gain[...,:3].argmax(-1),
                     np.zeros_like(narrow),np.full_like(narrow,fixed),linear.argmax(-1)])


def lock(folder):
    train,test = folder/'train.npz',folder/'test.npz'
    tx,train_ids = inputs(train,96)
    y = targets(train,96)[0]
    x,ids = inputs(test,48)
    np.testing.assert_array_equal(ids[:,0],np.repeat([2026122902,2026122903,2026122904],16))
    np.testing.assert_array_equal(ids[:,1],np.tile(np.arange(16),3))
    np.testing.assert_array_equal(ids[:,2],np.repeat(np.arange(154101,154104),16))
    np.testing.assert_array_equal(train_ids[:,0],np.repeat(np.arange(153001,153005),24))
    np.testing.assert_array_equal(train_ids[:,1],np.tile(np.arange(24),4))
    np.testing.assert_array_equal(train_ids[:,2],np.repeat(np.arange(154001,154005),24))
    assert not np.intersect1d(ids[:,0],train_ids[:,0]).size
    assert not np.intersect1d(ids[:,2],train_ids[:,2]).size
    assert not np.intersect1d(ids[:,2],ids[:,0]).size
    assert not np.intersect1d(train_ids[:,2],train_ids[:,0]).size
    models,values,choices = [],[],[]
    for j,seed in enumerate(SEEDS):
        ix = slice(24*j,24*(j+1))
        model = fit(tx[ix].reshape(120,14),y[ix].reshape(120,4),int(seed))
        scores = predict(model,x)
        choices.append(actions(*scores,model['extra'],model['fixed']))
        values.append(np.stack(scores))
        models.append(model)
    weights = {k:np.stack([m[k] for m in models]) for k in models[0]}
    decisions = np.stack(choices,axis=1)
    assert decisions.shape==(len(POLICIES),4,48,5)
    np.testing.assert_array_equal(decisions[...,1],decisions[...,4])
    return dict(**weights,train_ids=train_ids,test_ids=ids,seeds=SEEDS,
                scores=np.stack(values),decisions=decisions)


def estimate(x):
    assert x.shape==(48,) and np.isfinite(x).all()
    mu,se = float(x.mean()),float(x.std(ddof=1)/np.sqrt(48))
    if np.ptp(x)==0:
        se = 0.
    p = float(2*student.sf(abs(mu)/se,47)) if se else float(mu==0)
    h = student.ppf(.975,47)*se
    group = x.reshape(3,16).mean(axis=1)
    return dict(mean=mu,low=mu-h,high=mu+h,p=p,by_series=group.tolist(),paired=x.tolist())


def family(rows,names):
    previous = 0.
    for i,k in enumerate(sorted(names,key=lambda key:rows[key]['p'])):
        row = rows[k]
        adj = min(1.,max(previous,(len(names)-i)*row['p']))
        row.update(holm=adj,passed=bool(adj<=.05 and row['low']>0 and
                                        sum(m>0 for m in row['by_series'])>=2))
        previous = adj
    return all(rows[k]['passed'] for k in names)


def assign(metric,decisions):
    return np.take_along_axis(metric[None,None],decisions[...,None],axis=-1)[...,0]


def classes(y):
    g = y[...,:1]-y[...,1:]
    return (g < -TOL).all(-1),(g > TOL).any(-1)


def ratios(mask,correct):
    # The five contexts and the four readouts form a single line cluster.
    total = int(mask.sum())
    counts = mask.reshape(3,-1).sum(axis=1)
    n = int(mask.any(-1).sum())
    hits = (correct&mask).sum(axis=(1,2))
    margin = (mask*(correct.mean(axis=0)-.5)).mean(axis=1)
    return margin,dict(total=total,lines=n,by_series=counts.tolist(),
                       hits=hits.tolist(),fraction=float(hits.mean()/total) if total else None,
                       covered=bool(total>=30 and n>=12 and min(counts)>=4))


def indistinguishable(y):
    common = y[:,[1,4]].mean(axis=1).min(-1)
    separate = y[:,[1,4]].min(-1).mean(axis=1)
    assert ((common-separate)>=-1.e-12).all()
    return dict(common=common.mean(),separate=separate.mean(),gap=(common-separate).mean(),
                different_winner=int((y[:,1].argmin(-1)!=y[:,4].argmin(-1)).sum()))


def summarize(decisions,y,cur,old,mac):
    assert decisions.shape==(len(POLICIES),4,48,5)
    assert np.isin(decisions,np.arange(4)).all()
    assert np.array_equal(decisions[...,1],decisions[...,4])
    assert np.all(mac==mac[:,:1])
    selected = [assign(a,decisions) for a in (y,cur,old,mac)]
    chosen = selected[0]
    # Average over all 5! permutations. The assignment of any of the
    # five choices to each continuation has probability 1/5.
    prob = np.eye(4)[decisions[0]].mean(axis=2)
    shuffled = (prob[:,:,None,:]*y).sum(-1)
    np.testing.assert_allclose((prob[:,:,None,:]*mac).sum(-1).mean(-1),
                               selected[3][0].mean(-1),atol=1.e-8,rtol=0)
    mixed = int((np.ptp(decisions[0],axis=2)>0).any(axis=0).sum())
    bad,good = classes(y)
    safe,a = ratios(bad,decisions[0]==0)
    take,b = ratios(good,(y[...,0]-chosen[0])>TOL)
    cover = dict(decline=a,take=b,mixed=mixed,neutral=int((~bad&~good).sum()))
    rows = dict(decline=estimate(safe),take=estimate(take),
                shuffle=estimate((shuffled-chosen[0]).mean(axis=(0,2))))
    results = {}
    for j,key in enumerate(POLICIES):
        chosen_j = chosen[j]
        if j:
            rows[key] = estimate((chosen_j-chosen[0]).mean(axis=(0,2)))
        results[key] = dict(loss=chosen_j.mean(),current=selected[1][j].mean(),
                            old=selected[2][j].mean(),mac=selected[3][j].mean(),
                            regret=(chosen_j-y.min(-1)).mean(),
                            counts=np.bincount(decisions[j].ravel(),minlength=4).tolist(),
                            by_context=chosen_j.mean(axis=(0,1)).tolist(),
                            by_readout=chosen_j.mean(axis=(1,2)).tolist())
    main,extra = family(rows,MAIN),family(rows,PRACTICAL)
    primary = bool(main and a['covered'] and b['covered'] and mixed>=12)
    guard = bool(results['gain']['old']<=1.05*results['learn']['old'])
    return dict(primary=primary,practical=bool(primary and extra and guard),guard=guard,
                tests=rows,coverage=cover,policies=results,shuffle=shuffled.mean(),
                twins=indistinguishable(y),oracle=y.min(-1).mean(),
                order=list(POLICIES),actions=list(ACTIONS),main=list(MAIN),extra=list(PRACTICAL))


def run(root,out):
    out.mkdir(exist_ok=False)
    frozen = lock(root)
    np.savez_compressed(out/'frozen.npz',**frozen)
    print('Decisions fixed',flush=True)
    y,cur,old,mac = targets(root/'test.npz',48)
    np.savez_compressed(out/'outcomes.npz',loss=y,current=cur,old=old,mac=mac)
    report = summarize(frozen['decisions'],y,cur,old,mac)
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(report['primary'],report['practical'])


if __name__=='__main__':
    if len(sys.argv)!=3 or not __debug__:
        raise SystemExit('python3 -B route15.py LIFE_RESULTS NEWDIR')
    run(Path(sys.argv[1]),Path(sys.argv[2]))
