"""D-routing-23. Paired checks of value, cost and timing of paid observations."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import t as student

eq = np.testing.assert_array_equal


def paired(gain,series):
    """The unit of inference is a D0 family, not an individual decision."""
    x = np.asarray(gain,dtype=float)
    assert x.ndim==1 and x.shape==series.shape and np.isfinite(x).all()
    assert len(np.unique(series))==4
    n = len(x)
    mean = float(x.mean())
    se = float(x.std(ddof=1)/np.sqrt(n)) if np.ptp(x) else 0.
    half = float(student.isf(.025,n-1)*se)
    p = float(2*student.sf(abs(mean)/se,n-1)) if se else float(mean==0.)
    return dict(mean=mean,low=mean-half,high=mean+half,p=p,
                series=[float(x[series==s].mean()) for s in np.unique(series)],
                positive=int((x>0).sum()),negative=int((x<0).sum()))


def adjust(entries):
    assert entries
    bound = 0.
    for i,r in enumerate(sorted(entries.values(), key=lambda row:row['p'])):
        bound = min(1.,max(bound,(len(entries)-i)*r['p']))
        r['holm'] = bound
        r['passed'] = bound<=.05 and r['low']>0 and sum(x>0 for x in r['series'])>=3
    return all(r['passed'] for r in entries.values())


PANELS = dict(test=(231101,18,30),confirm=(231201,29,40))
MODES = ('full','h22','threshold','calibrated','rare','clock','nohistory','hold',
         'seed1','seed2','seed3','paced')
WORLDS = ('main','null','last','false','visible','decoy','high','low','quiet','hidden')
EVENT = (4,5,8,9)
CAP = 16
T = 48
L = 6
FEE = .0006
CHANGE = .00025
MARGIN = CAP*FEE/T


def validate(d,panel):
    base,lo,hi = PANELS[panel]
    eq(d['seeds'],[(s,i) for s in range(base,base+4) for i in range(32)])
    eq(d['modes'],MODES)
    if 'worlds' in d:
        eq(d['worlds'],WORLDS)
    s = d['switch']
    t = np.arange(T)
    assert s.shape==(128,) and np.issubdtype(s.dtype,np.integer) and np.isin(s,range(lo,hi+1)).all()
    assert d['width'].shape==(128,) and np.isin(d['width'],(3,6)).all()
    main = d['cause'][:,0]
    assert np.isin(main,range(3)).all()
    for k in (1,3,5,8):
        eq(d['cause'][:,k],-1)
    eq(d['cause'][:,2,:-1],-1)
    eq(d['cause'][:,2,-1],2)
    for k in (4,9):
        eq(d['cause'][:,k],np.where(t>=s[:,None],main,-1))
    fields = ('alarm','sigma','loc','cue','loss','diag','proposal','cause','route','action','J')
    for key in fields:
        x = d[key]
        assert x.shape[:3]==(128,10,T) and np.isfinite(x).all()
        for k,last in ((2,47),(3,47),(4,s[:,None]),(5,s[:,None])):
            mask = np.broadcast_to(t<last,(128,T))
            eq(x[:,1][mask],x[:,k][mask])
        mask = t<s[:,None]
        eq(x[:,8][mask],x[:,9][mask])
    for key in ('alarm','loc','sigma','cue','route'):
        x = d[key]
        eq(x[:,2],x[:,3])
        mask = t<=s[:,None]
        for a,b in ((4,5),(8,9)):
            eq(x[:,a][mask],x[:,b][mask])
    p,loss = d['proposal'],d['loss']
    assert p.shape==(128,10,T,5) and np.issubdtype(p.dtype,np.integer)
    assert np.isin(p,(-1,1,2,3,4,5,6,7,8)).all()
    assert ((p<=d['width'][:,None,None,None])|(p>=7)).all()
    eq(p[...,0],-1)
    eq(p[:,:,0,1],-1)
    assert loss.shape==(128,10,T,9) and (loss>=0.).all()
    healthy = d['cause']==-1
    eq(np.ptp(loss[healthy],axis=1),0.)
    eq(p[healthy][:,2:],-1)
    eq(d['diag'][healthy],-1)
    q,a,J = (d[k] for k in ('route','action','J'))
    assert q.shape==a.shape==J.shape==(128,10,T,12)
    assert np.issubdtype(q.dtype,np.integer) and np.issubdtype(a.dtype,np.integer)
    assert np.isin(q,range(5)).all() and not (q[:,:,0]==1).any()
    paid = q>=2
    spent = paid.cumsum(2)
    before = CAP-spent+paid
    assert (spent<=CAP).all()
    assert (spent[...,11]<=1+t//3).all()
    eq(paid[:,:,::8,4],before[:,:,::8,4]>0)
    eq(paid[...,5],np.broadcast_to(t%3==0,paid.shape[:-1]))
    eq(q[...,7],0)
    old = np.zeros_like(a)
    old[:,:,1:] = a[:,:,:-1]
    sel = np.take_along_axis(p,q,axis=-1)
    eq(np.where(sel<0,old,sel),a)
    mse = np.take_along_axis(loss,a,axis=-1)
    changed = a!=old
    np.testing.assert_allclose(J,mse+FEE*paid+CHANGE*changed,rtol=0.,atol=2.e-15)
    return old,paid,changed,before


def alternative(d,old):
    # Matched incoming action. Eligibility ignores stock, attempts never do.
    free = np.full(old.shape,np.inf)
    probe = free.copy()
    for k in range(5):
        proposed = d['proposal'][...,k,None]
        nxt = np.where(proposed<0,old,proposed)
        cost = np.take_along_axis(d['loss'],nxt,axis=-1)+FEE*(k>=2)+CHANGE*(nxt!=old)
        if k==1:
            cost[:,:,0] = np.inf
        if k<2:
            np.minimum(free,cost,out=free)
        else:
            np.minimum(probe,cost,out=probe)
    return free-d['J'],free>probe


def extract(x,step,offsets):
    idx = np.arange(len(step))[:,None,None]
    return x[idx,np.array(EVENT)[None,:,None],step[:,None,None]+np.array(offsets)[None,None,:]]


def delay(mask):
    return np.where(mask,np.arange(L)[None,None,:,None],L).min(axis=2)


def windows(d,paid,changed,remaining,helped,eligible):
    def six(x):
        return extract(x,d['switch'],range(L))
    attempt = six(paid)
    good = six(helped)
    quiet = ~extract(paid,d['switch'],range(-4,0)).any(2)
    lag = delay(good)
    first = delay(attempt)
    opportunity = six(eligible)
    J = six(d['J'])
    wait = np.arange(L)[None,None,:,None]<lag[:,:,None,:]
    return dict(pause=quiet,stock=six(remaining)[:,:,0],n=attempt.sum(2),changes=six(changed).sum(2),
                paid_at_signal=attempt[:,:,0],useful=good.sum(2),opportunities=opportunity.sum(2),
                feasible=(opportunity&(six(remaining)>0)).sum(2),
                first=first,delay=lag,waiting_cost=(J*wait).sum(2),window=J.mean(2),
                after_paid=attempt[:,:,1:].sum(2),after_helpful=good[:,:,1:].sum(2),
                after_J=J[:,:,1:].mean(2))


def contrasts(v):
    path = v['J'][:,0]
    primary = {'keep_h22':path[:,1]-path[:,0]+MARGIN}
    z = v['joint'].astype(int)
    for j in (1,2,3):
        primary['joint_'+MODES[j]] = z[:,0]-z[:,j]
    loss = v['window'].mean(1)
    lag = v['delay'][:,[0,3]].mean(1)
    practical = {'J_'+MODES[j]:loss[:,j]-loss[:,0] for j in (1,2,3,4,6)}
    practical.update({'delay_'+MODES[j]:lag[:,j]-lag[:,0] for j in (3,4)})
    return primary,practical


def event_summary(v,w,j):
    def col(k):
        return v[k][:,w,j]
    count = col('n')
    pause = col('pause')
    first = col('first')
    lag = col('delay')
    return dict(J=float(col('window').mean()),mean_first=float(first.mean()),
                mean_delay=float(lag.mean()),waiting_cost=float(col('waiting_cost').mean()),
                no_stock=int((col('stock')==0).sum()),first_at_signal=int(col('paid_at_signal').sum()),
                purchases=int(count.sum()),changes=int(col('changes').sum()),
                fees=float((count*FEE+col('changes')*CHANGE).sum()),
                repeats=int(np.maximum(count-1,0).sum()),
                repeated_lines=int((count>1).sum()),after_paid=int(col('after_paid').sum()),
                after_helpful=int(col('after_helpful').sum()),after_J=float(col('after_J').mean()),
                any_buy=int((first<L).sum()),any_help=int((lag<L).sum()),
                miss=int((lag==L).sum()),opportunities=int((col('opportunities')>0).sum()),
                feasible=int((col('feasible')>0).sum()),helpful=int(col('useful').sum()),
                pause=int(pause.sum()),resume=int(((first<L)&pause).sum()),
                resume_useful=int(((lag<L)&pause).sum()),
                first_counts=np.bincount(first,minlength=L+1).tolist(),
                delay_counts=np.bincount(lag,minlength=L+1).tolist())


def analyze(d,panel):
    old,paid,changed,remaining = validate(d,panel)
    gain,eligible = alternative(d,old)
    helped = paid&(gain>0.)
    assert (helped<=eligible).all()
    no_waste = ~paid[:,1].any(1)
    end = helped[:,2,-1]
    raw = dict(seeds=d['seeds'],switch=d['switch'],J=d['J'].mean(2),
               spent=paid.sum(2),changed=changed.sum(2),no_waste=no_waste,
               available=remaining[:,2,-1],eligible=eligible[:,2,-1],attempt=paid[:,2,-1],
               helpful=end,joint=no_waste&end,free_gain=gain[:,2,-1],
               gain=gain[...,0],possible=eligible[...,0],
               **windows(d,paid,changed,remaining,helped,eligible))
    main,other = contrasts(raw)
    ids = d['seeds'][:,0]
    main = {k:paired(x,ids) for k,x in main.items()}
    other = {k:paired(x,ids) for k,x in other.items()}
    ok = adjust(main)
    extra = adjust(other)
    scores = {}
    for j,key in enumerate(MODES):
        terminal = {label:int(raw[label][:,j].sum()) for label in
                    ('no_waste','eligible','attempt','helpful','joint')}
        terminal.update(no_stock=int((raw['available'][:,j]==0).sum()),
                        false_fee=float((FEE*paid[:,3,-1,j]+CHANGE*changed[:,3,-1,j]).sum()))
        scores[key] = dict(J=raw['J'][:,:,j].mean(0).tolist(),
                           spent=raw['spent'][:,:,j].sum(0).tolist(),
                           changed=raw['changed'][:,:,j].sum(0).tolist(),terminal=terminal,
                           events={WORLDS[k]:event_summary(raw,w,j) for w,k in enumerate(EVENT)},
                           mixed_J=float(raw['window'][:,:,j].mean()),
                           mean_delay=float(raw['delay'][:,[0,3],j].mean()))
    report = dict(primary=ok,practical=ok and extra,main=main,controls=other,
                  difference_h22=paired(raw['J'][:,0,1]-raw['J'][:,0,0],ids),policy=scores)
    return report,raw


def run(root,out):
    summary = dict(modes=MODES,worlds=WORLDS,events=EVENT,margin=MARGIN,inputs={})
    packed = {}
    for panel in PANELS:
        path = root/(panel+'.npz')
        summary['inputs'][path.name] = sha256(path.read_bytes()).hexdigest()
        with np.load(path,allow_pickle=False) as archive:
            summary[panel],values = analyze(dict(archive),panel)
        packed.update({panel+'_'+k:x for k,x in values.items()})
    for key in ('primary','practical'):
        summary[key] = all(summary[panel][key] for panel in PANELS)
    summary['passed'] = summary['practical']
    out.mkdir(exist_ok=False)
    np.savez_compressed(out/'paired.npz',**packed)
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print('D-routing-23',summary['primary'],summary['practical'])


if __name__=='__main__':
    if len(sys.argv)!=3 or not __debug__:
        raise SystemExit('python3 -B route23.py LIFE_RESULTS NEW_RESULTS')
    run(*map(Path,sys.argv[1:]))
