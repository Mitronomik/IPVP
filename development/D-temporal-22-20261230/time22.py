"""Paired forecasts and retention of a useful revision, D-temporal-22."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import t


def paired(values,series):
    """Only independent physical lineages enter this test."""
    x = np.asarray(values,dtype=float)
    group = np.asarray(series)
    assert x.ndim==1 and len(x)>1 and group.shape==x.shape
    assert np.isfinite(x).all() and len(np.unique(group))==4
    m = float(x.mean())
    se = float(x.std(ddof=1)/np.sqrt(len(x))) if np.ptp(x) else 0.
    width = float(t.isf(.025,len(x)-1)*se)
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


def segments(cause,minimum=3):
    """Yield the full post-switch runs. Exclude the initial run and short tails."""
    assert cause.ndim==1 and minimum>=1
    bounds = np.r_[np.flatnonzero(cause[1:]!=cause[:-1])+1,len(cause)]
    for start,stop in zip(bounds,bounds[1:]):
        if stop-start>=minimum:
            yield int(start),int(stop)

PANELS = dict(test=221101,confirm=221201)
HORIZONS = (1,4,12)
MODES = ('full','short','medium','legacy','paced','clock','reverse','threshold',
         'hold','seed1','seed2','seed3')
VERSIONS = ('full','seed1','seed2','seed3')
MAIN = ('four_zero','four_one','twelve_zero','twelve_one','twelve_four','twelve_legacy')
CONTROLS = ('useful_short','useful_threshold','loss_short','loss_threshold')
FLAGS = ('wrong_entry','tried','fell_back','returned_old','last_three','exact_three',
         'cheaper','useful','exact_useful')
TICKS = slice(1,37)
EQ = np.testing.assert_array_equal


def close(x,y):
    np.testing.assert_allclose(x,y,atol=2.e-14,rtol=1.e-10)


def kind(actions):
    return np.where(actions==0,-1,np.where(actions>=7,actions-6,0))


def unpack(path,panel):
    with np.load(path/(panel+'.npz'),allow_pickle=False) as data:
        EQ(data['modes'],MODES)
        d = {k:data[k][:,0] for k in ('cause','target','loss','proposal','route','action','J')}
        d.update(seeds=data['seeds'],width=data['width'],bounds=data['bounds'])
    with np.load(path/(panel+'-shadow.npz'),allow_pickle=False) as data:
        for k in ('pred','truth','individual','legacy','valid'):
            d[k] = data[k]
    validate(d,PANELS[panel])
    return d


def validate(d,base):
    n,t,m = 128,48,len(MODES)
    EQ(d['seeds'],[(j,i) for j in range(base,base+4) for i in range(32)])
    for key in ('seeds','bounds','width','cause','target','proposal','route','action'):
        assert np.issubdtype(d[key].dtype,np.integer)
    assert d['bounds'].shape==(n,2) and d['width'].shape==(n,)
    a,b = d['bounds'].T
    assert ((0<a)&(a<b)&(b<t)).all()
    assert np.isin(d['width'],(3,6)).all()
    assert d['cause'].shape==d['target'].shape==(n,t)
    assert np.isin(d['cause'],range(3)).all()
    assert ((d['target']>=0)&(d['target']<d['width'][:,None])).all()
    for k in ('loss','J','pred','truth','individual','legacy'):
        assert np.isfinite(d[k]).all()
    assert d['loss'].shape==(n,t,9) and (d['loss']>=0).all()
    q,active,price = d['route'],d['action'],d['J']
    assert q.shape==active.shape==price.shape==(n,t,m)
    assert np.isin(q,range(5)).all() and (q[:,0]!=1).all()
    assert ((q>=2).sum(1)<=16).all()
    proposal = d['proposal']
    assert proposal.shape==(n,t,5) and np.isin(proposal,(-1,1,2,3,4,5,6,7,8)).all()
    assert ((proposal<=d['width'][:,None,None])|(proposal>=7)).all()
    EQ(proposal[...,0],-1)
    old = np.zeros_like(active)
    old[:,1:] = active[:,:-1]
    chosen = np.take_along_axis(proposal,q,axis=-1)
    EQ(active,np.where(chosen<0,old,chosen))
    value = np.take_along_axis(d['loss'],active,axis=-1)
    close(price,value+.0006*(q>=2)+.00025*(active!=old))
    pred,actual,ind = d['pred'],d['truth'],d['individual']
    assert pred.shape==actual.shape==(n,t,3,5) and ind.shape==pred.shape+(3,)
    assert d['legacy'].shape==(n,t,5)
    close(pred,ind.mean(-1))
    for arr in (actual,pred,d['legacy']):
        close(arr[...,0],0.)
    paid = q[:,:,0]>=2
    valid = np.ones((n,t,5),bool)
    valid[:,0,1] = False
    valid[...,2:] = (paid.cumsum(1)-paid<16)[...,None]
    assert d['valid'].dtype==bool
    EQ(d['valid'],valid)
    EQ(q[:,:,0],np.where(valid,pred[:,:,2],np.inf).argmin(-1))
    proposed = np.where(proposal<0,old[...,:1],proposal)
    cost = np.take_along_axis(d['loss'],proposed,axis=-1)
    cost += .0006*(np.arange(5)>=2)+.00025*(proposed!=old[...,:1])
    close(actual[:,:,0][valid],(cost-cost[...,:1])[valid])
    close(actual[:,-1,1:][np.repeat(valid[:,-1:, :],2,axis=1)],
          np.repeat(actual[:,-1:,0],2,axis=1)[np.repeat(valid[:,-1:,:],2,axis=1)])


def forecast(y,p,legacy):
    """Controls forecast the same horizon target. The input dates match exactly."""
    assert p.shape==y.shape and y.shape[-1]==3
    assert legacy.shape==y.shape[:-1]
    def err(k,other):
        return ((other-y[:,:,k])**2-(p[:,:,k]-y[:,:,k])**2).mean(axis=1)
    return dict(four_zero=err(1,0),four_one=err(1,p[:,:,0]),
                twelve_zero=err(2,0),twelve_one=err(2,p[:,:,0]),
                twelve_four=err(2,p[:,:,1]),twelve_legacy=err(2,legacy))


def describe(y,p,legacy,mask):
    """Summaries within one group of positions, not independent samples."""
    n = int(mask.sum())
    rows = dict(events=n,lines=int(mask.any(1).sum()))
    if n==0:
        return rows
    a,b,c = y[mask],p[mask],legacy[mask]
    mse = lambda x: float(np.mean(x*x))
    for i,h in enumerate(HORIZONS):
        delta = b[:,i]-a[:,i]
        nz = np.abs(a[:,i])>1.e-14
        rows[str(h)] = dict(mse=mse(delta),bias=float(delta.mean()),zero=mse(a[:,i]),
            one=mse(b[:,0]-a[:,i]),repeated=mse(h*b[:,0]-a[:,i]),
            four=mse(b[:,1]-a[:,i]),legacy=mse(c-a[:,i]),
            nonzero=int(nz.sum()),right_sign=int((nz&(b[:,i]*a[:,i]>0)).sum()))
    return rows


def retention(d):
    """Class persistence and same-state comparison against carrying the entry action."""
    records,flags,actual,hold = [],[],[],[]
    for i,cause in enumerate(d['cause']):
        for a,b in segments(cause):
            active = d['action'][i,a:b]
            before = d['action'][i,a-1]
            correct = kind(active)==cause[a]
            wrong = kind(before)!=cause[a]
            tried = correct.any(axis=0)
            after = np.maximum.accumulate(correct,axis=0)&~correct
            back = (after&(kind(active)==kind(before))&(kind(before)==cause[a-1])).any(axis=0)
            keep = correct[-3:].all(axis=0)
            exact = keep.copy()
            if cause[a]==0:
                exact &= (active[-3:]==1+d['target'][i,b-3:b,None]).all(axis=0)
            baseline = d['loss'][i,a:b][:,before].sum(axis=0)
            bill = d['J'][i,a:b].sum(axis=0)
            cheaper = bill<baseline-1.e-14
            records.append((i,a,b,int(cause[a-1]),int(cause[a])))
            flags.append(np.stack((wrong,tried,after.any(axis=0),back,keep,exact,
                                   cheaper,wrong&keep&cheaper,wrong&exact&cheaper),axis=-1))
            actual.append(bill)
            hold.append(baseline)
    return dict(runs=np.array(records,dtype=int),flags=np.stack(flags),
                bill=np.stack(actual),frozen=np.stack(hold))


def policy_summary(z,n):
    line = z['runs'][:,0]
    counts = np.bincount(line,minlength=n)
    if not (counts>0).all():
        raise ValueError('Insufficient cause runs for practical comparison')
    ticks = z['runs'][:,2]-z['runs'][:,1]
    m = len(MODES)
    def byline(x):
        total = np.zeros((n,m))
        np.add.at(total,line,x)
        return total
    ok = byline(z['flags'][...,FLAGS.index('useful')])/counts[:,None]
    costs = byline(z['bill'])/np.bincount(line,weights=ticks,minlength=n)[:,None]
    rows = {}
    for j,key in enumerate(MODES):
        f = z['flags'][:,j]
        late = f[f[:,0]]
        counts_by_flag = {k:int(v.sum()) for k,v in zip(FLAGS,f.T)}
        rows[key] = dict(**counts_by_flag,tried_wrong=int(late[:,1].sum()),
            last_three_wrong=int(late[:,4].sum()),mean_useful=float(ok[:,j].mean()),
            J=float(costs[:,j].mean()))
    return rows,ok,costs


def analyze(d):
    n = len(d['seeds'])
    z = retention(d)
    by_policy,ok,cost = policy_summary(z,n)
    out = dict(segments=len(z['runs']),ticks=int((z['runs'][:,2]-z['runs'][:,1]).sum()),
               retention=by_policy,models={})
    y = d['truth'][:,TICKS,:,1]
    old = d['legacy'][:,TICKS,1]
    pred = np.concatenate((d['pred'][:,TICKS,:,1,None],d['individual'][:,TICKS,:,1]),axis=-1)
    a,b = d['bounds'].T
    high = (np.arange(1,37)<a[:,None])|(np.arange(1,37)>=b[:,None])
    changed = d['cause'][:,TICKS]!=d['cause'][:,:36]
    same = d['proposal'][:,TICKS,1]==d['action'][:,:36,0]
    masks = dict(all=np.ones_like(high),high=high,low=~high,switch=changed,
                 repeat=~changed,same=same,replace=~same)
    cols = []
    for j,version in enumerate(VERSIONS):
        k = MODES.index(version)
        p = pred[...,j]
        x = forecast(y,p,old)
        for control in ('short','threshold'):
            r = MODES.index(control)
            x['useful_'+control] = ok[:,k]-ok[:,r]
            x['loss_'+control] = cost[:,r]-cost[:,k]
        cols.append(np.column_stack([x[m] for m in MAIN+CONTROLS]))
        main,controls = ({m:paired(x[m],d['seeds'][:,0]) for m in keys} for keys in (MAIN,CONTROLS))
        primary = holm(main)
        practical = holm(controls) and primary
        scores = {label:describe(y,p,old,mask) for label,mask in masks.items()}
        out['models'][version] = dict(primary=primary,practical=practical,main=main,
                                      controls=controls,scores=scores)
    for k in ('primary','practical'):
        out[k] = out['models']['full'][k]
    z.update(seeds=d['seeds'],useful=ok,J=cost,delta=y,forecast=pred,legacy=old,high=high,
             switched=changed,unchanged_action=same,contrast=np.stack(cols,axis=1))
    return out,z


def run(root,out):
    summary = dict(inputs={},horizons=HORIZONS,modes=MODES,versions=VERSIONS,
                   fields=FLAGS,contrasts=MAIN+CONTROLS)
    out.mkdir(exist_ok=False)
    for name in PANELS:
        for suffix in ('.npz','-shadow.npz'):
            filename = name+suffix
            summary['inputs'][filename] = digest(root/filename)
        summary[name],arrays = analyze(unpack(root,name))
        np.savez_compressed(out/(name+'.npz'),**arrays)
        print(name,len(arrays['seeds']),'lines',summary[name]['segments'],'runs',
              'primary',summary[name]['primary'],'practical',summary[name]['practical'])
    for k in ('primary','practical'):
        summary[k] = all(summary[name][k] for name in PANELS)
    summary['passed'] = summary['practical']
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print('D-temporal-22',summary['passed'])


if __name__=='__main__':
    if len(sys.argv)!=3 or not __debug__:
        raise SystemExit('python3 -B time22.py LIFE_RESULTS NEW_RESULTS')
    run(Path(sys.argv[1]),Path(sys.argv[2]))
