"""D-routing-22. Budget timing on paired, continuous and terminal paths."""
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


def select(values,route):
    return np.take_along_axis(values,route[...,None],axis=-1)[...,0]

SETS = dict(test=221101,confirm=221201)
MAIN = ('short','medium','legacy','paced','clock','reverse','threshold','hold')
MODES = ('full',*MAIN,'seed1','seed2','seed3')
LIMIT = 16
T = 48
PRICE = .0006
CHANGE = .00025


def validate(d,first):
    route,action,bill = (d[k] for k in ('route','action','J'))
    assert route.shape==action.shape==bill.shape==(128,4,T,len(MODES))
    assert np.issubdtype(route.dtype,np.integer) and np.isin(route,range(5)).all()
    assert np.issubdtype(action.dtype,np.integer) and np.isfinite(bill).all()
    eq(d['seeds'],[(s,i) for s in range(first,first+4) for i in range(32)])
    eq(d['modes'],MODES)
    assert d['width'].shape==(128,) and np.isin(d['width'],(3,6)).all()
    for k in ('alarm','sigma','cue','cause','loss','proposal','route','action','J'):
        x = d[k]
        assert x.shape[:3]==(128,4,T) and np.isfinite(x).all()
        eq(x[:,1,:-1],x[:,2,:-1])
        eq(x[:,2,:-1],x[:,3,:-1])
    for k in ('alarm','sigma','cue','route'):
        eq(d[k][:,2],d[k][:,3])
    loss = d['loss']
    assert loss.shape==(128,4,T,9) and (loss>=0.).all()
    proposal = d['proposal']
    assert proposal.shape==(128,4,T,5) and np.issubdtype(proposal.dtype,np.integer)
    assert np.isin(proposal,(-1,1,2,3,4,5,6,7,8)).all()
    assert ((proposal<=d['width'][:,None,None,None])|(proposal>=7)).all()
    eq(proposal[...,0],-1)
    eq(proposal[:,:,0,1],-1)
    eq(d['cause'][:,2,-1],2)
    for k in (1,3):
        eq(d['cause'][:,k],-1)
        eq(np.ptp(loss[:,k],axis=-1),0.)
        eq(proposal[:,k,:,2:],-1)
    assert not (route[:,:,0]==1).any()
    paid = route>=2
    spent = paid.cumsum(2)
    assert (spent<=LIMIT).all()
    assert (spent[...,4]<=1+np.arange(T)//3).all()
    for j in (5,6):
        eq(paid[...,j],np.broadcast_to(np.arange(T)%3==0,paid.shape[:-1]))
    eq(route[:,:,::3,6],3)
    eq(route[...,8],0)
    old = np.zeros_like(action)
    old[:,:,1:] = action[:,:,:-1]
    change = np.take_along_axis(proposal,route,axis=-1)
    eq(action,np.where(change<0,old,change))
    parts = np.stack((np.take_along_axis(loss,action,axis=-1),
                      PRICE*paid,CHANGE*(action!=old)),axis=-1)
    np.testing.assert_allclose(bill,parts.sum(-1),rtol=0.,atol=2.e-15)
    return old,parts,spent


def bound(loss,proposal,route,previous,remaining,limit):
    """Backward DP with clairvoyance. Lanes are observed at the full policy's states."""
    n,w,ticks,states = loss.shape
    rows = np.arange(n*w)
    r = rows[:,None]
    a = np.arange(states)[None,:]
    future = np.zeros((n*w,states,limit+1))
    gaps,immediate,extended,slot = np.zeros((4,n*w,ticks))
    for t in range(ticks-1,-1,-1):
        possible = proposal[:,:,t].reshape(n*w,5)
        mse = loss[:,:,t].reshape(n*w,states)
        act,b,q = (z[:,:,t].reshape(n*w).astype(int) for z in (previous,remaining,route))
        value = np.full_like(future,np.inf)
        local = np.full((n*w,5),np.inf)
        total = np.full_like(local,np.inf)
        for k in range(5):
            if k==1 and not t:
                continue
            paid = int(k>=2)
            move = possible[:,k,None]
            next_a = np.where(move<0,a,move)
            charge = mse[r,next_a]+PRICE*paid+CHANGE*(next_a!=a)
            local[:,k] = charge[rows,act]
            # For given previous action, all admissible stocks share the same next action.
            v = future[r,next_a,:limit+1-paid]+charge[...,None]
            value[...,paid:] = np.minimum(value[...,paid:],v)
            total[:,k] = np.where(b>=paid,v[rows,act,np.maximum(b-paid,0)],np.inf)
        optimum = value[rows,act,b]
        gaps[:,t] = total[rows,q]-optimum
        immediate[:,t] = local[:,:2].min(1)-local[rows,q]
        extended[:,t] = total[:,:2].min(1)-total[rows,q]
        slot[:,t] = value[rows,act,np.maximum(b-1,0)]-optimum
        assert np.isfinite(gaps[:,t]).all() and (gaps[:,t]>=-1.e-13).all()
        assert (np.diff(value,axis=-1)<=1.e-13).all()
        future = value
    return dict(lower=future[:,0,limit].reshape(n,w)/ticks,dp_gap=gaps.reshape(n,w,ticks),
                immediate=immediate.reshape(n,w,ticks),extended=extended.reshape(n,w,ticks),
                last_token=slot.reshape(n,w,ticks))


def terminal(d,old,spent):
    """Shared-prefix control. A correct attempt must pay off vs both free actions."""
    act = old[:,2,-1,:,None]
    proposal = d['proposal'][:,2,-1,None,:]
    target = np.where(proposal<0,act,proposal)
    cost = np.take_along_axis(d['loss'][:,2,-1,None,:],target,axis=2)
    cost += PRICE*(np.arange(5)>=2)+CHANGE*(target!=act)
    free = cost[...,:2].min(2)
    available = free>cost[...,2:].min(2)
    final = d['route'][:,2,-1]
    chosen = select(cost,final)
    np.testing.assert_allclose(chosen,d['J'][:,2,-1],rtol=0.,atol=2.e-15)
    null_ok = spent[:,1,-1]==0
    tried = final>=2
    success = tried&(chosen<free)
    assert (success<=available).all()
    return dict(no_waste=null_ok,attempt=tried,helpful=success,eligible=available,
                free_gain=free-chosen,joint=null_ok&success)


def timing(route,spent):
    paid = route>=2
    progress = np.arange(T)
    first = np.where(paid,progress,T).min(-1)
    last = np.where(paid,progress,-1).max(-1)
    exhausted = np.where(spent==LIMIT,progress,T).min(-1)
    intervals = np.where(paid,progress-np.maximum.accumulate(
        np.where(np.roll(paid,1,axis=-1)&(progress>0),progress-1,-1),axis=-1),0)
    gaps = intervals[paid&(spent>1)]
    return dict(n=int(paid.sum()),first_half=int(paid[:,:T//2].sum()),untouched=int((last<0).sum()),
                spent=int((exhausted<T).sum()),early=int((exhausted<T//2).sum()),
                median_final_or_T=float(np.median(exhausted)),
                mean_interval=float(gaps.mean()) if gaps.size else None,
                remaining_half=float((LIMIT-spent[:,T//2-1]).mean()),
                mean_first_or_T=float(first.mean()),distribution=np.bincount(route.ravel(),minlength=5).tolist())

def analyze(d,first):
    old,parts,spent = validate(d,first)
    route,bill = d['route'],d['J']
    q = route[...,0]
    stock = LIMIT-spent[...,0]+(q>=2)
    oracle = bound(d['loss'],d['proposal'],q,old[...,0],stock,LIMIT)
    line = bill.mean(axis=2)
    np.testing.assert_allclose(line[:,:,0]-oracle['lower'],oracle['dp_gap'].mean(-1),atol=2.e-14)
    assert (line>=oracle['lower'][...,None]-2.e-14).all()
    ids = d['seeds'][:,0]
    endpoint = terminal(d,old,spent)
    joint = endpoint['joint'].astype(int)
    common = endpoint['eligible'][:,[0,3,7]].all(axis=1)
    late = bill[:,0,T//2:].mean(1)
    gain = line[:,0,1:9]-line[:,0,:1]
    main = {k:paired(x,ids) for k,x in zip(MAIN,gain.T,strict=True)}
    side = dict(late_legacy=paired(late[:,3]-late[:,0],ids),
                joint_legacy=paired(joint[:,0]-joint[:,3],ids),
                joint_threshold=paired(joint[:,0]-joint[:,7],ids))
    primary = adjust(main)
    practical = adjust(side) and primary
    scores,limits,term = {},{},{}
    for i,k in enumerate(MODES):
        x = parts[:,0,:,i]
        s = line[:,0,i]
        scores[k] = dict(J=float(s.mean()),late=float(late[:,i].mean()),
                         parts=x.mean((0,1)).tolist(),changes=int((x[...,2]>0).sum()),
                         J_by_series=[float(s[ids==j].mean()) for j in np.unique(ids)])
        limits[k] = timing(route[:,0,:,i],spent[:,0,:,i])
        term[k] = {key:int(endpoint[key][:,i].sum()) for key in ('no_waste','attempt','helpful','eligible','joint')}
        term[k].update(joint_common=int(joint[common,i].sum()),no_stock=int((spent[:,2,-2,i]==LIMIT).sum()),
                       final_waste=int((route[:,1,-1,i]>=2).sum()),
                       J_end=bill[:,1:,-1,i].mean(0).tolist())
    paid = q[:,0]>=2
    now,future = (oracle[k][:,0][paid] for k in ('immediate','extended'))
    same = route[:,0,:,0]==route[:,0,:,7]
    dp = dict(J=oracle['lower'].mean(0).tolist(),loss=oracle['dp_gap'][:,0].mean(0).reshape(2,-1).mean(1).tolist(),
              now=int((now>0).sum()),future=int((future>0).sum()),delayed=int(((now<=0)&(future>0)).sum()),
              reversed=int(((now>0)&(future<=0)).sum()),total=len(now),
              margin=oracle['last_token'][:,0].mean(0).reshape(2,-1).mean(1).tolist())
    report = dict(primary=primary,practical=practical,main=main,controls=side,policy=scores,
                  timing=limits,terminal=term,common=int(common.sum()),dp=dp,
                  same_route_threshold=int(same.sum()),same_line_threshold=int(same.all(1).sum()))
    raw = dict(seeds=d['seeds'],J=line,late=late,parts=parts[:,0].mean(1),common=common,
               remaining=stock.astype(np.int8),gain=gain,**oracle,**endpoint)
    return report,raw


def run(root,out):
    summary = dict(modes=MODES,inputs={})
    packed = {}
    for part,first in SETS.items():
        path = root/(part+'.npz')
        summary['inputs'][path.name] = sha256(path.read_bytes()).hexdigest()
        with np.load(path,allow_pickle=False) as archive:
            summary[part],values = analyze(dict(archive),first)
        packed.update({part+'_'+k:v for k,v in values.items()})
    for key in ('primary','practical'):
        summary[key] = all(summary[k][key] for k in SETS)
    summary['passed'] = summary['practical']
    out.mkdir(exist_ok=False)
    np.savez_compressed(out/'paired.npz',**packed)
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print('D-routing-22',summary['primary'],summary['practical'])


if __name__=='__main__':
    if len(sys.argv)!=3 or not __debug__:
        raise SystemExit('python3 -B route22.py LIFE_RESULTS NEW_RESULTS')
    run(*map(Path,sys.argv[1:]))
