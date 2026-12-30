"""Information timing and sustained useful revisions, D-temporal-23."""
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

PANELS = dict(test=231101,confirm=231201)
MODES = ('full','h22','threshold','calibrated','rare','clock','nohistory','hold',
         'seed1','seed2','seed3','paced')
WORLDS = ('main','null','last','false','visible','decoy','high','low','quiet','hidden')
PAIRS = ((0,6),(7,0))
CONTROLS = ('h22','calibrated','nohistory')
MAIN = ('drop','recovery','additional_history')
SECONDARY = tuple(k+'_'+m for k in ('useful','loss') for m in CONTROLS)
FLAGS = ('wrong_entry','tried','fell_back','last_three','exact_three','cheaper','useful','exact_useful')
KIND = np.array([-1,0,0,0,0,0,0,1,2])
EQ = np.testing.assert_array_equal


def validate(d,panel):
    n,w,t,m = 128,10,48,12
    EQ(d['modes'],MODES)
    EQ(d['worlds'],WORLDS)
    base = PANELS[panel]
    EQ(d['seeds'],[(j,i) for j in range(base,base+4) for i in range(32)])
    assert np.isin(d['width'],(3,6)).all()
    assert d['bounds'].shape==(n,2) and d['switch'].shape==(n,)
    a,b = d['bounds'].T
    assert ((11<=a)&(a<=15)&(29<=b)&(b<=34)).all()
    lo,hi = (18,30) if panel=='test' else (29,40)
    assert ((lo<=d['switch'])&(d['switch']<=hi)).all()
    for k in ('cue','cause','target','loc'):
        assert d[k].shape==(n,w,t)
    for k in ('J','loss','sigma','alarm'):
        assert np.isfinite(d[k]).all()
    assert d['loss'].shape==(n,w,t,9) and (d['loss']>=0).all()
    EQ(d['cue'][:,:,0],-1)
    assert np.isin(d['cue'][:,:,1:],(0,1,2)).all()
    q,active = d['route'],d['action']
    assert q.shape==active.shape==d['J'].shape==(n,w,t,m)
    assert np.isin(q,range(5)).all() and (q[:,:,0]!=1).all()
    assert ((q>=2).sum(2)<=16).all()
    assert d['proposal'].shape==(n,w,t,5) and d['diag'].shape==(n,w,t,3)
    EQ(d['proposal'][...,0],-1)
    old = np.zeros_like(active)
    old[:,:,1:] = active[:,:,:-1]
    chosen = np.take_along_axis(d['proposal'],q,axis=-1)
    EQ(active,np.where(chosen<0,old,chosen))
    value = np.take_along_axis(d['loss'],active,axis=-1)
    bill = value+.0006*(q>=2)+.00025*(active!=old)
    np.testing.assert_allclose(d['J'],bill,atol=2.e-14,rtol=0.)
    assert np.isin(d['cause'][:,0],range(3)).all()
    for p,(low,high) in enumerate(PAIRS):
        for k in ('sigma','alarm','loss','diag','target','loc','cause'):
            EQ(d[k][:,low],d[k][:,high])
        EQ(d['proposal'][:,low,:,2:],d['proposal'][:,high,:,2:])
        different = d['cue'][:,low]!=d['cue'][:,high]
        prior = different.cumsum(1)==0
        assert prior[np.arange(n),d['bounds'][:,p]-1].all()
        for k in ('route','action','J','proposal'):
            EQ(d[k][:,low][prior],d[k][:,high][prior])
    for k in ('sigma','alarm','cue','loc'):
        EQ(d[k][:,8],d[k][:,9])
    past = np.arange(t)[None,:]<d['switch'][:,None]
    for k in ('loss','diag','proposal','route','action','J'):
        EQ(d[k][:,8][past],d[k][:,9][past])
    EQ(q[np.arange(n),8,d['switch']],q[np.arange(n),9,d['switch']])


def first(mask):
    """First matching tick along time, -1 if none. Other axes remain independent."""
    return np.where(mask.any(1),mask.argmax(1),-1)


def window(start):
    t = np.arange(48).reshape((1,48)+(1,)*(start.ndim-1))
    u = start[:,None]
    return (u>=0)&(t>=u)&(t<u+6)


def latency(paid,start):
    step = first(paid&window(start))
    return np.where(step<0,6,step-start)


def signal(cue):
    mask = np.zeros_like(cue,bool)
    mask[:,2:] = cue[:,2:]!=cue[:,1:-1]
    return mask


def diagnostic(d,w):
    q = d['route'][:,w]
    diag = np.take_along_axis(d['diag'][:,w],np.maximum(0,q.astype(int)-2),axis=-1)
    return np.where(q>=2,diag,-1)


def paired_times(d):
    # Axes of per-mode outcomes: line, boundary, side L/H, policy.
    n,_,_,m = d['route'].shape
    out = {}
    anchors = []
    for p,pair in enumerate(PAIRS):
        g = d['bounds'][:,p]
        block = window(g)
        u = first(block&(d['cue'][:,pair[0]]!=d['cue'][:,pair[1]]))
        anchors.append(u)
        for side,w in enumerate(pair):
            cue = d['cue'][:,w]
            paid = d['route'][:,w]>=2
            diag = diagnostic(d,w)
            mismatch = (diag>=0)&(cue[...,None]!=diag)
            seen = first(block[...,None]&mismatch)
            ready = np.where(seen<0,-1,seen+1)
            change = first(block&signal(cue))
            before = (np.arange(48)<g[:,None])[...,None]
            prior4 = before & (np.arange(48)[None,:,None]>=g[:,None,None]-4)
            count = (before&paid).sum(1)
            data = dict(spent=count,paused=~(prior4&paid).any(1),
                        delay=latency(paid,u[:,None]),bought=(block[...,None]&paid).sum(1),
                        from_boundary=latency(paid,g[:,None]),
                        after_change=latency(paid,change[:,None]),
                        after_conflict=latency(paid,ready),conflict_ready=ready,
                        changed_at=np.broadcast_to(change[:,None],(n,m)))
            for key,arr in data.items():
                if key not in out:
                    out[key] = np.empty((n,2,2,m),dtype=arr.dtype)
                out[key][:,p,side] = arr
    out['anchor'] = np.column_stack(anchors)
    out['response'] = out['delay'][:,:,1]-out['delay'][:,:,0]
    for k in ('spent','paused'):
        EQ(out[k][:,:,0],out[k][:,:,1])
    return out


def hidden_feedback(d):
    # Before choosing, quiet and hidden have identical public inputs. Only the
    # actually chosen observation, error and applied correction can diverge.
    q = d['route']
    action = d['action']
    def observable(w):
        return (np.take_along_axis(d['loss'][:,w],action[:,w],axis=-1),
                diagnostic(d,w),action[:,w])
    diff = np.logical_or.reduce([x!=y for x,y in zip(observable(8),observable(9))])
    tick = first(diff)
    through = (np.arange(48)[None,:,None]<=tick[:,None])|(tick[:,None]<0)
    EQ(q[:,8][through],q[:,9][through])
    assert ((tick<0)|(tick>=d['switch'][:,None])).all()
    start = np.where((tick<0)|(tick==47),-1,tick+1)
    return dict(feedback=tick,quiet_delay=latency(q[:,8]>=2,start),
                hidden_delay=latency(q[:,9]>=2,start),
                available=np.where(start<0,0,np.minimum(6,48-start)))


def physical(d):
    records,flags,bills,keeps,first_hit,first_probe,first_stable = [],[],[],[],[],[],[]
    cue = signal(d['cue'][:,0])
    active = d['action'][:,0]
    n,_,m = active.shape
    for i,cause in enumerate(d['cause'][:,0]):
        for a,b in segments(cause):
            v = np.flatnonzero(cue[i,a:b])
            if not len(v):
                records.append((i,a,b,int(cause[a-1]),int(cause[a]),-1))
                flags.append(np.zeros((m,len(FLAGS)),bool))
                bills.append(np.zeros(m))
                keeps.append(np.zeros(m))
                for x in (first_hit,first_probe,first_stable):
                    x.append(np.full(m,-1,int))
                continue
            v = int(v[0]+a)
            records.append((i,a,b,int(cause[a-1]),int(cause[a]),v))
            old = active[i,v-1]
            current = active[i,v:b]
            wrong = KIND[old]!=cause[a]
            hit = KIND[current]==cause[a]
            paid = d['route'][i,0,v:b]>=2
            tried = hit.any(0)
            fell = (np.maximum.accumulate(hit,axis=0)&~hit).any(0)
            late = hit[-3:].all(0)&(b-v>=3)
            exact = late.copy()
            if cause[a]==0:
                exact &= (current[-3:]==d['target'][i,0,v:b,None][-3:]+1).all(0)
            actual = d['J'][i,0,v:b].sum(0)
            frozen = d['loss'][i,0,v:b][:,old].sum(0)
            cheaper = actual<frozen-1e-14
            flags.append(np.stack((wrong,tried,fell,late,exact,cheaper,wrong&late&cheaper,
                                   wrong&exact&cheaper),axis=-1))
            bills.append(actual)
            keeps.append(frozen)
            first_hit.append(np.where(tried,hit.argmax(0),-1))
            first_probe.append(np.where(paid.any(0),paid.argmax(0),-1))
            ending = np.logical_and.accumulate(hit[::-1],axis=0)[::-1]
            first_stable.append(np.where(late,ending.argmax(0),-1))
    line,_,stop,_,_,at = np.asarray(records).T
    counts = np.bincount(line,minlength=n)
    ticks = np.bincount(line,weights=np.where(at>=0,stop-at,0),minlength=n).astype(int)
    success,cost = np.zeros((2,n,m))
    np.add.at(success,line,np.array(flags)[:,:,FLAGS.index('useful')])
    np.add.at(cost,line,bills)
    return dict(runs=np.array(records),flags=np.stack(flags),bill=np.stack(bills),frozen=np.stack(keeps),
                first_hit=np.stack(first_hit),first_probe=np.stack(first_probe),
                first_stable=np.stack(first_stable),counts=counts,ticks=ticks,
                useful=success/np.maximum(counts[:,None],1),J=cost/np.maximum(ticks[:,None],1))


def diagnostics(d,z):
    def describe(delay,mask):
        x = delay[mask]
        return dict(n=len(x),purchased=int((x<6).sum()),
                    mean_delay=float(x.mean()) if len(x) else None)
    cue = signal(d['cue'][:,0])[:,2:]
    change = np.diff(d['cause'][:,0],axis=1)[:,1:]!=0
    report = dict(segments=len(z['runs']),ticks=int(z['ticks'].sum()),
        no_suffix=int((z['ticks']==0).sum()),no_segment=int((z['counts']==0).sum()),
        missing_signal=int((z['runs'][:,-1]<0).sum()),
        late_signal=int(((z['runs'][:,-1]>=0)&(z['runs'][:,2]-z['runs'][:,-1]<3)).sum()),
        changes=int(change.sum()),change_signal=int((cue&change).sum()),
        stable=int((~change).sum()),stable_signal=int((cue&~change).sum()),
        policies={})
    for j,key in enumerate(MODES):
        f = z['flags'][:,j]
        info = {name:int(v.sum()) for name,v in zip(FLAGS,f.T)}
        h = z['available'][:,j]==6
        info.update(useful_rate=float(z['useful'][:,j].mean()),J=float(z['J'][:,j].mean()),
                    hidden=describe(z['hidden_delay'][:,j],h),quiet=describe(z['quiet_delay'][:,j],h),
                    no_feedback=int((z['feedback'][:,j]<0).sum()))
        for p,name in enumerate(('drop','recovery')):
            row = dict(response=float(z['response'][:,p,j].mean()))
            for k,side in enumerate(('L','H')):
                get = lambda field: z[field][:,p,k,j]
                seen = z['anchor'][:,p]>=0
                paid = get('spent')>0
                pause = get('paused')
                row[side] = dict(anchor=describe(get('delay'),seen),
                    no_budget=int((get('spent')==16).sum()),purchases=float(get('bought').mean()),
                    from_boundary=describe(get('from_boundary'),np.ones_like(seen)),
                    after_pause=describe(get('from_boundary'),pause),
                    after_prior_purchase_and_pause=describe(get('from_boundary'),pause&paid),
                    after_change=describe(get('after_change'),get('changed_at')>=0),
                    after_conflict=describe(get('after_conflict'),get('conflict_ready')>=0))
            info[name] = row
        report['policies'][key] = info
    return report


def analyze(d):
    z = dict(seeds=d['seeds'],bounds=d['bounds'],switch=d['switch'],
             **paired_times(d),**hidden_feedback(d),**physical(d))
    r = z['response']
    deltas = dict(drop=r[:,0,0],recovery=r[:,1,0],
                  additional_history=(r[:,:,0]-r[:,:,MODES.index('nohistory')]).mean(1))
    for other in CONTROLS:
        j = MODES.index(other)
        deltas['useful_'+other] = z['useful'][:,0]-z['useful'][:,j]
        deltas['loss_'+other] = z['J'][:,j]-z['J'][:,0]
    z['contrast'] = np.column_stack([deltas[name] for name in MAIN+SECONDARY])
    out = diagnostics(d,z)
    for family,keys in (('main',MAIN),('controls',SECONDARY)):
        out[family] = {k:paired(deltas[k],z['seeds'][:,0]) for k in keys}
    out['primary'] = holm(out['main'])
    out['practical'] = holm(out['controls']) and out['primary'] and out['no_segment']==0
    return out,z


def run(root,out):
    summary = dict(inputs={},modes=MODES,worlds=WORLDS,pairs=PAIRS,
                   fields=FLAGS,contrasts=MAIN+SECONDARY)
    out.mkdir(exist_ok=False)
    for panel in PANELS:
        name = panel+'.npz'
        summary['inputs'][name] = digest(root/name)
        with np.load(root/name,allow_pickle=False) as source:
            d = dict(source)
        validate(d,panel)
        s,z = analyze(d)
        summary[panel] = s
        np.savez_compressed(out/name,**z)
        print(panel,len(z['seeds']),'lines',s['segments'],'runs',
              'primary',s['primary'],'practical',s['practical'])
    for k in ('primary','practical'):
        summary[k] = all(summary[name][k] for name in PANELS)
    summary['passed'] = summary['practical']
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print('D-temporal-23',summary['passed'])


if __name__=='__main__':
    if len(sys.argv)!=3 or not __debug__:
        raise SystemExit('python3 -B time23.py LIFE_RESULTS NEW_RESULTS')
    run(Path(sys.argv[1]),Path(sys.argv[2]))
