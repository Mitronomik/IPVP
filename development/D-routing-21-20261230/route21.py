"""D-routing-21. Paid diagnostics on paired continuous lives under equal tariffs."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import t


def paired(gain,series):
    """Inference is across lives. Repeated decisions within a life are dependent."""
    x = np.asarray(gain,dtype=float)
    assert x.ndim==1 and x.shape==series.shape and np.isfinite(x).all()
    n = len(x)
    mean = float(x.mean())
    se = float(x.std(ddof=1)/np.sqrt(n)) if np.ptp(x) else 0.
    half = float(t.isf(.025,n-1)*se)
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

SETS = dict(test=211101,confirm=211201)
MAIN = ('always','never','hold','self','reverse','quiet','random','clock')
CONTROLS = ('shuffle','type_self','type_reverse','type_quiet')
MODES = ('full',*MAIN,*CONTROLS)
ROUTES = ('keep','read','self','reverse','quiet')
PROBE = .0006
CHANGE = .00025
CAP = 16
T = 48
eq = np.testing.assert_array_equal


def replay(loss,proposal,route):
    """Use only the addressed proposal at each step. Carry a rejected change."""
    assert route.shape==proposal.shape[:3]
    assert np.issubdtype(route.dtype,np.integer) and np.isin(route,range(5)).all()
    assert not (route[...,0]==1).any() and ((route>=2).sum(-1)<=CAP).all()
    active = np.zeros(route.shape[:2],dtype=int)
    action = np.empty(route.shape,dtype=int)
    next_action = select(proposal,route)
    for i,proposed in enumerate(np.moveaxis(next_action,2,0)):
        active = np.where(proposed<0,active,proposed)
        action[...,i] = active
    previous = np.concatenate([np.zeros_like(action[...,:1]),action[...,:-1]],axis=2)
    mse = select(loss[:,None,:,:],action)
    parts = np.stack((mse,PROBE*(route>=2),CHANGE*(action!=previous)),axis=-1)
    return action,previous,parts


def validate(d,first):
    seeds,route,action,price = [d[k] for k in ('seeds','route','action','J')]
    eq(seeds,[(s,i) for s in range(first,first+4) for i in range(32)])
    shape = (128,3,T)
    assert d['width'].shape==(128,) and np.isin(d['width'],(3,6)).all()
    assert d['modes'].tolist()==list(MODES)
    assert route.shape==action.shape==price.shape==shape+(len(MODES),)
    loss,scores,proposal = d['loss'],d['scores'],d['proposal']
    assert loss.shape==(128,T,9) and scores.shape==proposal.shape==shape+(5,)
    assert np.isfinite(loss).all() and (loss>=0).all() and np.isfinite(scores).all()
    assert np.issubdtype(proposal.dtype,np.integer)
    assert np.isin(proposal,(-1,1,2,3,4,5,6,7,8)).all()
    assert ((proposal<=d['width'][:,None,None,None])|(proposal>=7)).all()
    eq(proposal[...,0],-1)
    assert d['cause'].shape==(128,T) and np.isin(d['cause'],range(3)).all()
    assert d['high'].shape==shape and d['high'].dtype==bool
    a,b = d['bounds'].T
    assert np.isin(a,range(11,16)).all() and np.isin(b,range(29,35)).all()
    t = np.arange(T)
    eq(d['high'][:,0],(t<a[:,None])|(t>=b[:,None]))
    eq(d['high'][:,1],t<a[:,None])
    eq(d['high'][:,2],True)
    paid = route>=2
    q = route[...,0]
    ticks = paid[...,0]
    available = ticks.cumsum(-1)-ticks<CAP
    feasible = np.ones_like(scores,dtype=bool)
    feasible[...,0,1] = False
    feasible[...,2:] = available[...,None]
    eq(q,np.where(feasible,scores,np.inf).argmin(-1))
    eq(route[...,1],np.broadcast_to((t>0).astype(int),shape))
    assert not (route[...,2]==1).any()
    eq(route[...,3],0)
    for j in range(3):
        eq(paid[...,4+j],np.broadcast_to(t%3==0,shape))
        eq(route[:,:,::3,4+j],j+2)
        eq(paid[...,10+j],ticks)
        eq(route[...,10+j][ticks],j+2)
    eq(paid[...,7].sum(-1),CAP)
    eq(paid[...,8],np.broadcast_to(t%3==0,shape))
    eq(route[...,0,9],q[...,0])
    eq(np.sort(route[...,9],axis=-1),np.sort(q,axis=-1))
    parts = []
    for j in range(len(MODES)):
        actual,_,p = replay(loss,proposal,route[...,j])
        eq(actual,action[...,j])
        np.testing.assert_allclose(p.sum(-1),price[...,j],rtol=0.,atol=2.e-15)
        parts.append(p)
    return np.stack(parts,axis=-2),feasible


def local(d,feasible):
    q = d['route'][...,0]
    actual,previous,parts = replay(d['loss'],d['proposal'],q)
    candidate = np.where(d['proposal']<0,previous[...,None],d['proposal'])
    costs = np.take_along_axis(d['loss'][:,None,:,:],candidate,axis=-1)
    costs += PROBE*(np.arange(5)>=2)+CHANGE*(candidate!=previous[...,None])
    selected = select(costs,q)
    np.testing.assert_allclose(selected,parts.sum(-1),rtol=0,atol=2.e-15)
    free = np.where(feasible[...,:2],d['scores'][...,:2],np.inf).argmin(-1)
    gain = select(costs,free)-selected
    mask_cost = np.where(feasible,costs,np.inf)
    oracle = mask_cost.argmin(-1)
    regret = selected-mask_cost.min(-1)
    changed = actual!=select(candidate,free)
    missed = (q<2)&(mask_cost[...,2:].min(-1)<selected)
    return dict(free=free,gain=gain,oracle=oracle,regret=regret,changed=changed,missed=missed)


def group(q,s,mask,available):
    mask = np.broadcast_to(mask,q.shape)
    paid = mask&(q>=2)
    skipped = mask&(q<2)&available
    return dict(n=count(mask),paid=count(paid),optional_skip=count(skipped),
                route=[int((mask&(q==i)).sum()) for i in range(5)],
                helped=count(paid&(s['gain']>0)),hurt=count(paid&(s['gain']<0)),
                tied=count(paid&(s['gain']==0)),changed=count(paid&s['changed']),
                missed=count(mask&s['missed']),regret=avg(s['regret'],mask),
                paid_gain=avg(s['gain'],paid),opportunities=count(mask&available))


def summarize(ids,q,s,d,available):
    cause = d['cause'][:,None,:]
    starts = np.arange(T)>0
    switches = np.diff(cause,axis=-1,prepend=cause[...,:1])!=0
    paid = q>=2
    pause = np.zeros_like(paid)
    pause[...,3:] = ~np.lib.stride_tricks.sliding_window_view(paid,3,axis=-1)[...,:-1,:].any(-1)
    pause &= paid.cumsum(-1)>paid.astype(int)
    masks = dict(all=True,high=d['high']&starts,low=~d['high']&starts,
                 changed=switches,repeated=(~switches)&starts,
                 after_pause=pause&available)
    for i,label in enumerate(('self','motor','world')):
        masks[label] = cause==i
    for width in (3,6):
        masks['width'+str(width)] = d['width'][:,None,None]==width
    for s0 in np.unique(ids[:,0]):
        masks[str(s0)] = ids[:,None,None,0]==s0
    for i,label in enumerate(('HLH','HLL','HHH')):
        masks[label] = (np.arange(3)==i)[None,:,None]
        masks[label+'_after_pause'] = masks[label]&pause&available
    groups = {name:group(q,s,mask,available) for name,mask in masks.items()}
    freq = np.stack([(q==i).sum(-1) for i in range(5)],axis=-1)
    distinct = (freq[...,2:]>0).sum(-1)
    used = paid.sum(-1)
    # Early exhaustion means at least one later step without a free purchase slot.
    early = paid[...,:-1].sum(-1)==CAP
    worlds = {}
    cuts = (*('HLH','HLL','HHH'),*(str(s) for s in np.unique(ids[:,0])))
    for label in cuts:
        k = np.broadcast_to(masks[label],q.shape)[...,0]
        worlds[label] = dict(no_purchases=int((used[k]==0).sum()),
                            one_type=int((distinct[k]==1).sum()),
                            all_spent=int((used[k]==CAP).sum()),
                            early=int(early[k].sum()),mean_paid=float(used[k].mean()))
    eligible = available&starts
    counts = {key:count(((q==j)&eligible) if j<2 else q==j) for j,key in enumerate(ROUTES)}
    counts['diverse'] = count(distinct>=2)
    return groups,worlds,counts,freq


def analyze(d,first):
    parts,feasible = validate(d,first)
    ids,q = d['seeds'],d['route'][...,0]
    step = local(d,feasible)
    groups,worlds,counts,freq = summarize(ids,q,step,d,feasible[...,2])
    coverage = all(r['lines']>=12 for r in counts.values())
    cost = parts.sum(-1)
    byline = cost.mean((1,2))
    paired_gain = byline[:,1:]-byline[:,:1]
    sub = parts.mean((1,2))
    contributions = sub[:,1:]-sub[:,:1]
    np.testing.assert_allclose(paired_gain,contributions.sum(-1),rtol=0,atol=1.e-12)
    np.testing.assert_allclose(contributions[:,len(MAIN):,1],0.,rtol=0,atol=1.e-15)
    main,controls = {},{}
    for k,key in enumerate(MAIN+CONTROLS):
        (main if k<len(MAIN) else controls)[key] = paired(paired_gain[:,k],ids[:,0])
    primary = adjust(main)
    practical = adjust(controls) and primary and coverage
    fixed = np.stack([replay(d['loss'],d['proposal'],np.where(q<2,q,j))[2].sum(-1)
                      for j in range(2,5)],axis=-1)
    policy = {key:dict(J=float(byline[:,i].mean()),mse=float(sub[:,i,0].mean()),
                       probes=int((d['route'][...,i]>=2).sum()),
                       updates=int((parts[...,i,2]>0).sum())) for i,key in enumerate(MODES)}
    report = dict(coverage=coverage,primary=primary,practical=practical,counts=counts,main=main,
                  controls=controls,groups=groups,worlds=worlds,policy=policy,
                  breakdown={key:contributions[:,i].mean(0).tolist() for i,key in enumerate(MAIN+CONTROLS)},
                  fixed_free_choices=fixed.mean((0,1,2)).tolist())
    raw = dict(seeds=ids,route=q,freq=freq,available=feasible[...,2],line_J=byline,
               gain_line=paired_gain,contributions=contributions,fixed=fixed,**step)
    return report,raw


def run(root,out):
    summary = dict(modes=MODES,routes=ROUTES,parts=('mse','probe','change'),inputs={})
    data = {}
    for part,first in SETS.items():
        path = root/(part+'.npz')
        summary['inputs'][path.name] = sha256(path.read_bytes()).hexdigest()
        with np.load(path,allow_pickle=False) as archive:
            summary[part],values = analyze(dict(archive),first)
        data.update({part+'_'+k:v for k,v in values.items()})
    for key in ('primary','practical'):
        summary[key] = all(summary[k][key] for k in SETS)
    summary['passed'] = summary['practical']
    out.mkdir(exist_ok=False)
    np.savez_compressed(out/'paired.npz',**data)
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print('D-routing-21',summary['primary'],summary['practical'])


if __name__=='__main__':
    if len(sys.argv)!=3 or not __debug__:
        raise SystemExit('python3 -B route21.py LIFE_RESULTS NEW_RESULTS')
    run(*map(Path,sys.argv[1:]))
