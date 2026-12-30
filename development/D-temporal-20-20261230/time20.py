"""D-temporal-20. Assess how current evidence and history change attribution."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
from scipy.stats import t


def paired(values,series):
    """Treat a lineage, including all its continuations, as the observation."""
    x = np.asarray(values,dtype=float)
    group = np.asarray(series)
    assert x.ndim==1 and len(x)>1 and group.shape==x.shape
    assert np.isfinite(x).all() and len(np.unique(group))==4
    m = float(x.mean())
    se = float(x.std(ddof=1)/np.sqrt(len(x))) if np.ptp(x) else 0.
    width = float(t.ppf(.975,len(x)-1)*se)
    p = float(2*t.sf(abs(m)/se,len(x)-1)) if se else float(m==0)
    return dict(mean=m,low=m-width,high=m+width,p=p,
                series=[float(x[group==g].mean()) for g in np.unique(group)],
                positive=int(np.sum(x>0)),negative=int(np.sum(x<0)),lines=len(x))


def holm(rows):
    assert rows
    adj = 0.
    for i,r in enumerate(sorted(rows.values(),key=lambda z:z['p'])):
        adj = min(1.,max(adj,r['p']*(len(rows)-i)))
        r.update(holm=adj,passed=bool(adj<=.05 and r['low']>0 and
                                     sum(m>0 for m in r['series'])>=3))
    return all(r['passed'] for r in rows.values())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()



MODES = ('full','stale','nohistory')
SETS = {'test':201101, 'confirm':201201}
CONTRASTS = ('switch_acc','switch_J','return_acc','return_J','interaction_acc','interaction_J',
             'repeat_acc','repeat_J','switch_margin','return_margin')
STAGES = ('first','repeat','switch','return','keep','third')
PRICE = .00025
EQ = np.testing.assert_array_equal


def transitions(cause):
    """Class transitions are shared by all three matched histories of one line."""
    assert cause.shape==(128,3,4)
    EQ(np.sort(cause,axis=1),np.broadcast_to(np.arange(3)[None,:,None],cause.shape))
    EQ(cause[:,:,0],cause[:,:,1])
    assert np.all(cause[:,:,1]!=cause[:,:,2])
    last = cause[:,:,3]
    pattern = np.where(last==cause[:,:,0],0,np.where(last==cause[:,:,2],1,2))
    EQ(pattern,np.repeat(pattern[:,:1],3,axis=1))
    kind = pattern[:,0]
    for group in kind.reshape(4,32):
        EQ(np.bincount(group,minlength=3),[12,10,10])
    return kind


def extract(path,seed):
    with np.load(path,allow_pickle=False) as z:
        ids,cause,n,tariff,loss = (z[k] for k in ('seeds','cause','width','tariff','loss'))
        modes = z['modes'].tolist()
        assert len(set(modes))==len(modes)
        cols = [modes.index(k) for k in MODES]
        prob = z['prob'][...,cols,:]
        node,action,route = (z[k][...,cols] for k in ('node','action','route'))
    EQ(ids,[(j,k) for j in range(seed,seed+4) for k in range(32)])
    kind = transitions(cause)
    assert n.shape==(128,) and np.isin(n,[3,6]).all()
    assert prob.shape==(*cause.shape,3,3)
    assert node.shape==route.shape==action.shape==prob.shape[:-1]
    assert tariff.shape==(128,4,4) and loss.shape==(*cause.shape,9)
    for x in (ids,cause,n,node,action,route):
        assert np.issubdtype(x.dtype,np.integer)
    for x in (prob,tariff,loss):
        assert np.isfinite(x).all() and (x>=0).all()
    EQ(tariff[:,:,0],0)
    assert (prob<=1.).all()
    np.testing.assert_allclose(prob.sum(-1),1.,rtol=1.e-6,atol=1.e-8)
    assert np.isin(route,np.arange(4)).all()
    assert ((node>=0)&(node<n[:,None,None,None])).all()
    EQ(route,np.repeat(route[...,:1],3,axis=-1))
    # Stale: actual previous Full posterior and node, not recursively stale.
    for a in (prob,node,action):
        EQ(a[:,:,0,0],a[:,:,0,1])
        EQ(a[:,:,1:,1],a[:,:,:-1,0])
    guess = prob.argmax(-1)
    confidence = prob.max(-1)
    expected = np.where(confidence<.60,0,np.where(guess==0,node+1,guess+6))
    EQ(action,expected)
    mse = np.take_along_axis(loss,action,axis=-1)
    fee = np.take_along_axis(tariff[:,None],route,axis=-1)
    j = mse+PRICE*(action!=0)+fee
    return dict(ids=ids,kind=kind,cause=cause,route=route[...,0],action=action,guess=guess,
                confidence=confidence,mse=mse,J=j,fee=fee[...,0])


def describe(d,stage,subset):
    metrics = {}
    for i,mode in enumerate(MODES):
        def read(k):
            return d[k][subset,:,stage,i]
        correct = read('guess')==d['cause'][subset,:,stage]
        picked = read('action')
        count = int((picked!=0).sum())
        metrics[mode] = dict(accuracy=float(correct.mean()),J=float(read('J').mean()),
                         mse=float(read('mse').mean()),confidence=float(read('confidence').mean()),
                         declines=int(correct.size-count),incorrect_accepted=int((~correct&(picked!=0)).sum()),
                         actions_changed=int((picked!=d['action'][subset,:,stage,0]).sum()))
    return dict(lines=int(subset.sum()),events=3*int(subset.sum()),modes=metrics)


def analyze(d):
    # For longitudinal interaction, form the difference of changes within a line.
    correct = (d['guess']==d['cause'][...,None]).astype(int)
    accuracy = (correct[...,:1]-correct[...,1:]).mean(axis=1)
    cost = (d['J'][...,1:]-d['J'][...,:1]).mean(axis=1)
    switched = [accuracy[:,2,0],cost[:,2,0]]
    returned = d['kind']==0
    series = d['ids'][:,0]
    samples = [*switched,accuracy[returned,3,0],cost[returned,3,0],
               switched[0]-accuracy[:,1,0],switched[1]-cost[:,1,0],
               accuracy[:,1,1],cost[:,1,1],cost[:,2,1]+PRICE,cost[returned,3,1]+PRICE]
    main,controls = {},{}
    for k,(label,sample) in enumerate(zip(CONTRASTS,samples,strict=True)):
        where = series[returned] if label.startswith('return_') else series
        (main if k<6 else controls)[label] = paired(sample,where)
    changes = (d['action'][...,1:]!=d['action'][...,:1]).any(axis=1)
    coverage = dict(stale_switch=int(changes[:,2,0].sum()),stale_return=int(changes[returned,3,0].sum()),
                    history_repeat=int(changes[:,1,1].sum()))
    primary = holm(main) and min(coverage['stale_switch'],coverage['stale_return'])>=12
    practical = holm(controls) and primary and coverage['history_repeat']>=12
    any_line = np.ones(128,bool)
    profile = {k:describe(d,min(3,i),any_line if i<3 else d['kind']==i-3)
               for i,k in enumerate(STAGES)}
    raw = dict(switch=float(cost[:,2,1].mean()),returning=float(cost[returned,3,1].mean()))
    table = dict(main=main,controls=controls,coverage=coverage,profile=profile,unshifted_J=raw,
                 primary=primary,practical=practical)
    return table,dict(**d,accuracy_gain=accuracy,cost_gain=cost,**{'contrast_'+k:s for k,s in zip(CONTRASTS,samples)})


def run(root,out):
    summary = dict(inputs={},modes=MODES,contrasts=CONTRASTS,margin=PRICE)
    paired_data = {}
    for key,seed in SETS.items():
        p = root/(key+'.npz')
        summary['inputs'][p.name] = digest(p)
        summary[key],arrays = analyze(extract(p,seed))
        paired_data.update({key+'_'+k:v for k,v in arrays.items()})
    for key in ('primary','practical'):
        summary[key] = all(summary[s][key] for s in SETS)
    summary['passed'] = summary['practical']
    out.mkdir(exist_ok=False)
    np.savez_compressed(out/'paired.npz',**paired_data)
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print('D-temporal-20',summary['primary'],summary['practical'])


if __name__=='__main__':
    if len(sys.argv)!=3 or not __debug__:
        raise SystemExit('python3 -B time20.py LIFE_RESULTS NEW_RESULTS')
    run(*map(Path,sys.argv[1:]))
