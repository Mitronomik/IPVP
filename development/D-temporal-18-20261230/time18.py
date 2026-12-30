"""D-temporal-18. Evaluate paired histories of continuing RNN policies."""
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


MODES = ('full','blank','shuffle','recent','direct','fixed')
LABELS = (*MODES[1:4],'mask',*MODES[4:])
SETS = {'test':181101,'confirm':181201}
eq = np.testing.assert_array_equal


def check_cost(start,action,ledger,ctrl):
    route,act = np.moveaxis(action,-1,0)
    assert np.isin(route,[0,1,2]).all() and np.isin(act,[0,1]).all()
    eq(act[route!=2],route[route!=2])
    assert np.isin(start,[3,6,9]).all() and not route[start==9].any()
    end = start+3*act
    unit = 1200*end*(end+6)
    u,v = start*(start+6),(start+3)*(start+9)
    paid = (route==2)*(1360*(u+v)+240*u+480*np.where(start==3,3,2)*u)
    extra = (paid+ctrl)[...,None]*np.array([1,0,0,0])
    steps = (810000-extra)//unit[...,None]
    eq(steps,ledger[...,3])
    eq(extra+unit[...,None]*steps,ledger[...,2])
    return end,paid


def extract(path,seed):
    with np.load(path,allow_pickle=False) as z:
        ids,law = z['seeds'],z['law']
        eq(ids,[(s,i) for s in range(seed,seed+4) for i in range(32)])
        assert law.shape==(128,4) and np.isin(law,[0,1]).all()
        modes = z['modes'].tolist()
        assert len(set(modes))==len(modes)
        cols = [modes.index(k) for k in MODES]
        log,ledger = z['log'][:,cols],z['ledger'][:,cols]
        local,aim,valid = z['local'],z['local_action'],z['local_valid']
    assert log.shape==(128,6,4,10) and ledger.shape==(128,6,4,4,4)
    assert local.shape==(128,4,2,4,4) and aim.shape==(128,4,2,2)
    assert valid.shape==(128,4) and valid.dtype==np.bool_
    for a in (log,ledger,local,aim):
        assert np.isfinite(a).all()
    assert (ledger>=0).all() and (local>=0).all()
    start,action = log[...,2],log[...,:2]
    control = np.broadcast_to(np.array([12000]*5+[0])[None,:,None],start.shape)
    end,paid = check_cost(start,action,ledger,control)
    eq(end,log[...,3])
    eq(paid,log[...,5])
    eq(control,log[...,6])
    eq(start[:,:,1:],end[:,:,:-1])
    eq(start[:,:,0],np.broadcast_to(start[:,0,:1],start[:,:,0].shape))
    assert not (action[:,4,:,0]==2).any() and not action[:,5].any()
    for j in (1,2,3):
        prefix = 1 if j==1 else 2
        eq(action[:,0,:prefix],action[:,j,:prefix])
        eq(ledger[:,0,:prefix],ledger[:,j,:prefix])

    # The current trial may become a memory item only at the next decision.
    trial = action[:,0,:,0]==2
    latest = np.maximum.accumulate(trial*np.arange(1,5),axis=1)
    prev = np.column_stack((np.zeros(len(ids),int),latest[:,:-1]))
    eq(valid,prev>0)
    age = np.where(valid,np.arange(1,5)-prev,0)
    assert not local[~valid].any() and not aim[~valid].any()
    eq(local[:,:,0][valid],ledger[:,0][valid])
    eq(aim[:,:,0][valid],action[:,0][valid])
    local_start = np.broadcast_to(start[:,0,:,None],aim.shape[:-1])
    check_cost(local_start[valid],aim[valid],local[valid],12000)
    same = valid & (aim[:,:,0]==aim[:,:,1]).all(-1)
    eq(local[:,:,0][same],local[:,:,1][same])
    return dict(ids=ids,law=law,action=action,start=start,ledger=ledger,local=local,
                aim=aim,age=age)


def loss(x):
    return (.8*x[...,0]+.2*x[...,1]+5.e-10*x[...,2]).mean(-1)


def count(mask):
    return dict(events=int(mask.sum()),lines=int(mask.any(axis=1).sum()))


def analyze(ids,law,action,start,ledger,local,aim,age):
    actual,branches = loss(ledger),loss(local)
    valid = age>0
    delta = np.where(valid,branches[:,:,1]-branches[:,:,0],0.)
    gains = actual[:,1:]-actual[:,:1]
    gains = np.concatenate((gains[:,:3],delta[:,None],gains[:,3:]),axis=1)
    by_line = gains.mean(-1)
    main,controls,changed = {},{},{}
    for j,label in enumerate(LABELS):
        (main if j<4 else controls)[label] = paired(by_line[:,j],ids[:,0])
        if j<3:
            changed[label] = count((action[:,0]!=action[:,j+1]).any(-1))
    changed['mask'] = count(valid & (aim[:,:,0]!=aim[:,:,1]).any(-1))
    eligible = valid & (start[:,0]<9)
    opportunity = dict(valid=count(valid),eligible=count(eligible),
                       capped=count(valid & ~eligible),
                       two_records=count(np.broadcast_to(np.arange(4)>=2,valid.shape)),
                       age={str(k):count(age==k) for k in (1,2,3)})
    coverage = (opportunity['eligible']['lines']>=12 and
                all(x['lines']>=12 for x in changed.values()))
    profile = {}
    for j,label in enumerate(MODES):
        x = ledger[:,j]
        profile[label] = dict(loss=float(actual[:,j].mean()),current=float(x[...,0].mean()),
                              old=float(x[...,1].mean()),mac=float(x[...,2].mean()),
                              final_old=float(x[:,-1,-1,1].mean()),
                              trials=count(action[:,j,:,0]==2),growth=count(action[:,j,:,1]==1))
    guard = profile['full']['final_old']<=1.05*profile['fixed']['final_old']
    main_ok,extra_ok = holm(main),holm(controls)
    primary = main_ok and coverage
    practical = primary and extra_ok and guard
    summary = dict(main=main,controls=controls,changed=changed,opportunity=opportunity,
                   coverage=coverage,guard=guard,profile=profile,primary=primary,practical=practical)
    arrays = dict(ids=ids,law=law,action=action,loss=actual,age=age,local_action=aim,
                  local_loss=branches,gain=gains,paired=by_line)
    return summary,arrays


def run(root,out):
    summary = dict(modes=MODES,contrasts=LABELS,inputs={})
    arrays = {}
    for name,seed in SETS.items():
        path = root/(name+'.npz')
        summary['inputs'][path.name] = digest(path)
        summary[name],block = analyze(**extract(path,seed))
        arrays.update({name+'_'+k:v for k,v in block.items()})
    for key in ('primary','practical'):
        summary[key] = all(summary[name][key] for name in SETS)
    summary['passed'] = summary['practical']
    out.mkdir(exist_ok=False)
    np.savez_compressed(out/'paired.npz',**arrays)
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print('D-temporal-18',summary['primary'],summary['practical'])


if __name__=='__main__':
    if len(sys.argv)!=3 or not __debug__:
        raise SystemExit('python3 -B time18.py LIFE_RESULTS NEW_RESULTS')
    run(*map(Path,sys.argv[1:]))
