"""D-temporal-21. Score contextual memory use on independent longitudinal trials."""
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



PANELS = {'test':211101,'confirm':211201}
MODES = ('full','always','never')
WORLDS = ('restore','distort','stable')
OFFSETS = {'before':-6,'early':0,'late':6}
STAGES = ('drop','return')
MAIN = ('reduce','reuse')
CONTROLS = ('vs_always','vs_never','force_read','force_hold')
MIN_LINES = 12
MEASURE = .0006
CHANGE = .00025
EQ = np.testing.assert_array_equal


def transitions(cause):
    """0 initial, 1 same run, 2 changed, 3 first tick back after another run."""
    assert cause.ndim==2
    stage = np.zeros_like(cause,dtype=int)
    last = np.full(len(cause),-1)
    for t0 in range(1,cause.shape[1]):
        new = cause[:,t0]!=cause[:,t0-1]
        stage[:,t0] = np.where(new,2+(cause[:,t0]==last),1)
        last = np.where(new,cause[:,t0-1],last)
    return stage


def window(array,bound,start):
    """Gather six aligned events of each line for all worlds."""
    ids = bound[:,None]+np.arange(start,start+6)
    assert ids.min()>=0 and ids.max()<array.shape[2]
    return np.take_along_axis(array,ids[:,None,:],axis=2)


def price(loss,action,prior,route):
    e = np.take_along_axis(loss[:,None,:],action[...,None],axis=-1)[...,0]
    return e+MEASURE*(route>=2)+CHANGE*(action!=prior)


def unpack(file,seed):
    with np.load(file,allow_pickle=False) as src:
        names = src['modes'].tolist()
        assert len(names)==len(set(names))
        pick = [names.index(k) for k in MODES]
        route,action,bill = (src[k][...,pick] for k in ('route','action','J'))
        ids,width,bounds,cause,witness,high,honest,cue,loss,proposal,scores = (
            src[k] for k in ('seeds','width','bounds','cause','witness','high',
                             'honest','cue','loss','proposal','scores'))
    N,W,T = 128,3,48
    tick = np.arange(T)
    for a in (ids,width,bounds,cause,witness,cue,proposal,route,action):
        assert np.issubdtype(a.dtype,np.integer)
    EQ(ids,[(j,k) for j in range(seed,seed+4) for k in range(32)])
    assert width.shape==(N,) and np.isin(width,[3,6]).all()
    assert bounds.shape==(N,2)
    a,b = bounds.T
    assert np.isin(a,range(11,16)).all() and np.isin(b,range(29,35)).all()
    assert cause.shape==witness.shape==(N,T)
    assert np.isin(cause,range(3)).all() and np.isin(witness,range(3)).all()
    assert high.shape==honest.shape==cue.shape==(N,W,T)
    assert high.dtype==honest.dtype==np.bool_
    assert proposal.shape==scores.shape==(N,W,T,5)
    assert route.shape==action.shape==bill.shape==(N,W,T,len(MODES))
    assert loss.shape==(N,T,9) and np.isfinite(loss).all() and (loss>=0.).all()
    assert np.isfinite(bill).all() and (bill>=0.).all()
    EQ(high[:,0],(tick<a[:,None])|(tick>=b[:,None]))
    EQ(high[:,1],tick<a[:,None])
    EQ(high[:,2],True)
    EQ(cue[:,:,0],-1)
    assert np.isin(cue[:,:,1:],range(3)).all()
    EQ(honest[:,:,0],False)
    EQ(honest[:,:,1:],cue[:,:,1:]==witness[:,None,:-1])
    EQ(proposal[...,0],-1)
    EQ(proposal[:,:,0,1],-1)
    valid = (proposal==-1)|((proposal>=1)&(proposal<=width[:,None,None,None]))|np.isin(proposal,[7,8])
    assert valid.all()
    read = proposal[:,:,1:,1]
    assert (read>0).all()
    EQ(np.where(read>=7,read-6,0),cue[:,:,1:])
    for one,two,border in ((2,1,a),(0,1,b)):
        same = tick<border[:,None]
        for x in (cue,honest,route,action,bill,proposal):
            EQ(x[:,one][same],x[:,two][same])
    assert np.isin(route,range(5)).all()
    assert (route[:,:,0]!=1).all() and ((route>=2).sum(axis=2)<=16).all()
    EQ(route[:,:,0,1],0)
    EQ(route[:,:,1:,1],1)
    assert (route[...,2]!=1).all()
    prior = np.zeros_like(action)
    prior[:,:,1:] = action[:,:,:-1]
    chosen = np.take_along_axis(proposal,route,axis=-1)
    EQ(action,np.where(chosen==-1,prior,chosen))
    for j in range(len(MODES)):
        np.testing.assert_allclose(price(loss,action[...,j],prior[...,j],route[...,j]),
                                   bill[...,j],atol=1.e-13,rtol=1.e-11,equal_nan=False)
    # Force only free decisions at the current Full state. Keep all paid routes unchanged.
    q,current,prev = route[...,0],action[...,0],prior[...,0]
    alt_read = np.where((q==0)&(tick>0),proposal[...,1],current)
    alt_hold = np.where(q==1,prev,current)
    alternatives = np.stack([alt_read,alt_hold],axis=-1)
    local = np.stack([price(loss,z,prev,q) for z in (alt_read,alt_hold)],axis=-1)
    return dict(ids=ids,bounds=bounds,cause=cause,witness=witness,cue=cue,high=high,
                honest=honest,route=route,action=action,J=bill,stage=transitions(cause),
                local=local,alternatives=alternatives)


def profile(d,mask):
    q = d['route'][...,0]
    assert mask.shape==q.shape and not mask[:,:,0].any()
    n = int(mask.sum())
    counts = dict(lines=int(mask.any(axis=(1,2)).sum()),events=n)
    if not n:
        return counts
    paid = q>=2
    use = q==1
    match = d['cue']==d['cause'][:,None,:]
    count = lambda x:int((mask&x).sum())
    return dict(**counts,read=count(use),paid=count(paid),faithful=count(d['honest']),
                correct_cue=count(match),read_correct=count(match&use),
                J={mode:float(d['J'][...,i][mask].mean()) for i,mode in enumerate(MODES)})


def analyze(d):
    groups = d['ids'][:,0]
    q = d['route'][...,0]
    use = q==1
    profile_rows = {}
    samples,coverage = {},{}
    for i,phase in enumerate(STAGES):
        bound = d['bounds'][:,i]
        rel = np.arange(q.shape[2])-bound[:,None]
        profile_rows[phase] = {}
        for label,j in OFFSETS.items():
            f = (rel>=j)&(rel<j+6)
            profile_rows[phase][label] = {
                name:profile(d,f[:,None,:]&(np.arange(3)[None,:,None]==w))
                for w,name in enumerate(WORLDS)}
        def aligned(x):
            return window(x,bound,OFFSETS['late'])
        gate = aligned(use)
        good = (2,0)[i]
        world = (1,0)[i]
        samples[MAIN[i]] = gate[:,good].mean(1)-gate[:,1].mean(1)
        coverage[MAIN[i]] = int((gate[:,good]!=gate[:,1]).any(1).sum())
        full = d['J'][...,0]
        samples[CONTROLS[i]] = aligned(d['J'][...,i+1]-full)[:,world].mean(1)
        samples[CONTROLS[i+2]] = aligned(d['local'][...,i]-full)[:,world].mean(1)
        changed = aligned(d['alternatives'][...,i]!=d['action'][...,0])[:,world]
        coverage[CONTROLS[i+2]] = int(changed.any(1).sum())
    by_cause = {}
    for value,kind in enumerate(('repeat','change','return'),1):
        m = d['stage'][:,None,:]==value
        by_cause[kind] = {'H':profile(d,m&d['high']),'L':profile(d,m&~d['high'])}
    main,controls = ({k:paired(samples[k],groups) for k in family} for family in (MAIN,CONTROLS))
    primary = holm(main) and min(coverage[k] for k in MAIN)>=MIN_LINES
    practical = holm(controls) and primary and min(coverage[k] for k in CONTROLS[2:])>=MIN_LINES
    return dict(primary=primary,practical=practical,coverage=coverage,main=main,
                controls=controls,profile=profile_rows,by_cause=by_cause),{
        **d,'contrast':np.column_stack([samples[k] for k in MAIN+CONTROLS])}


def run(root,out):
    summary = dict(inputs={},modes=MODES,worlds=WORLDS,contrasts=MAIN+CONTROLS,
                   minimum=MIN_LINES,offsets=OFFSETS)
    out.mkdir(exist_ok=False)
    for name,seed in PANELS.items():
        p = root/(name+'.npz')
        summary['inputs'][p.name] = digest(p)
        summary[name],arrays = analyze(unpack(p,seed))
        np.savez_compressed(out/(name+'.npz'),**arrays)
        print(name,len(arrays['ids']),'lineages, coverage',summary[name]['coverage'])
    for k in ('primary','practical'):
        summary[k] = all(summary[name][k] for name in PANELS)
    summary['passed'] = summary['practical']
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print('D-temporal-21',summary['passed'])


if __name__=='__main__':
    if len(sys.argv)!=3 or not __debug__:
        raise SystemExit('python3 -B time21.py LIFE_RESULTS NEW_RESULTS')
    run(Path(sys.argv[1]),Path(sys.argv[2]))
