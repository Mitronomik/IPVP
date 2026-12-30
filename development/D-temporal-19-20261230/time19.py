"""D-temporal-19. Test a predictive sensorimotor map."""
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


MODES = ('full','blank','stale','shuffled','nod0','nograph')
CONTRASTS = ('blank','shuffled','stale_change','interaction',
             'nod0','nograph','forecast_nod0','forecast_nograph')
SETS = {'test':191101,'confirm':191201}
EQ = np.testing.assert_array_equal


def errors(points):
    return np.square(points).sum(axis=-1)


def extract(root,name,seed):
    with np.load(root/(name+'.npz'),allow_pickle=False) as z:
        ids,motor,law = z['seeds'],z['motor'],z['law']
    EQ(ids,[(j,k) for j in range(seed,seed+4) for k in range(32)])
    assert motor.shape==law.shape==(128,4)
    assert np.isin(law,[0,1]).all() and np.isin(motor,[0,1,2,3]).all()
    changed = motor[:,1:]!=motor[:,:-1]
    assert (changed.any(1) & (~changed).any(1)).all()
    with np.load(root/(name+'-moves.npz'),allow_pickle=False) as z:
        modes = z['names'].tolist()
        assert sorted(modes)==sorted(MODES)
        cols = [modes.index(k) for k in MODES]
        goal,start,vel = z['goal'],z['start'],z['velocity']
        forecast,truth,action = (z[k][:,:,cols] for k in ('forecast','truth','action'))
    assert start.shape==goal.shape==vel.shape==(128,4,4,2)
    assert forecast.shape==truth.shape==(128,4,6,4,4,5,2)
    assert action.shape==(128,4,6,4,4)
    for arr in (start,goal,vel,forecast,truth,action):
        assert np.isfinite(arr).all()
    # Predictions determine the command. The score uses its real consequence.
    target = goal[:,:,None,:,None,None,:]
    EQ(action,errors(forecast-target).argmin(-1))
    action = action.astype(int)
    for k in range(1,len(MODES)):
        EQ(truth[:,:,0,:,0],truth[:,:,k,:,0])
    for arr in (forecast,truth,action):
        EQ(arr[:,0,0],arr[:,0,2])
    costs = errors(truth-target)
    selected = np.take_along_axis(costs,action[...,None],axis=-1)[...,0]
    regret = selected-costs.min(-1)
    first = errors(forecast[:,:,:,:,0]-truth[:,:,:,:,0]).mean(axis=(3,4))
    different = (action[:,:,:,:,0]!=action[:,:,:1,:,0]).sum(-1)
    return dict(ids=ids,motor=motor,law=law,loss=selected.mean(axis=(3,4)),
                initial=selected[...,0].mean(-1),final=selected[...,-1].mean(-1),
                forecast=first,regret=regret.mean(axis=(3,4)),different=different)


def mean_at(matrix,group):
    # The first decision has no orientation transition.
    mask = np.column_stack((np.zeros(len(group),bool),group))
    assert mask.shape==matrix.shape and mask.any(1).all()
    return (matrix*mask).sum(1)/mask.sum(1)


def analyze(ids,motor,law,loss,initial,final,forecast,regret,different):
    change = motor[:,1:]!=motor[:,:-1]
    diff = loss-loss[:,:,:1]
    avg = diff.mean(1)
    error = (forecast-forecast[:,:,:1]).mean(1)
    switched = mean_at(diff[:,:,2],change)
    kept = mean_at(diff[:,:,2],~change)
    gain = np.column_stack((avg[:,1],avg[:,3],switched,switched-kept,
                            avg[:,4],avg[:,5],error[:,4],error[:,5]))
    main,controls = {},{}
    for k,label in enumerate(CONTRASTS):
        (main if k<4 else controls)[label] = paired(gain[:,k],ids[:,0])
    coverage = dict(blank=int(different[:,:,1].any(1).sum()),
                    shuffled=int(different[:,:,3].any(1).sum()),
                    stale_change=int((change & (different[:,1:,2]>0)).any(1).sum()))
    main_ok,extra_ok = holm(main),holm(controls)
    primary = main_ok and min(coverage.values())>=12
    practical = primary and extra_ok
    profile = {}
    for j,key in enumerate(MODES):
        profile[key] = dict(loss=float(loss[:,:,j].mean()),initial=float(initial[:,:,j].mean()),
                            final=float(final[:,:,j].mean()),forecast=float(forecast[:,:,j].mean()),
                            regret=float(regret[:,:,j].mean()),different=int(different[:,:,j].sum()),
                            change=float(mean_at(loss[:,:,j],change).mean()),
                            same=float(mean_at(loss[:,:,j],~change).mean()))
    summary = dict(main=main,controls=controls,coverage=coverage,
                   profile=profile,primary=primary,practical=practical,
                   stale_same=float(kept.mean()),changed=int(change.sum()),
                   unchanged=int((~change).sum()))
    data = dict(ids=ids,motor=motor,law=law,loss=loss,initial=initial,final=final,
                forecast=forecast,regret=regret,different=different,gain=gain)
    return summary,data


def run(root,out):
    summary = dict(inputs={},modes=MODES,contrasts=CONTRASTS)
    arrays = {}
    for name,seed in SETS.items():
        for suffix in ('.npz','-moves.npz'):
            path = root/(name+suffix)
            summary['inputs'][path.name] = digest(path)
        summary[name],block = analyze(**extract(root,name,seed))
        arrays.update({name+'_'+k:v for k,v in block.items()})
    for key in ('primary','practical'):
        summary[key] = all(summary[name][key] for name in SETS)
    summary['passed'] = summary['practical']
    out.mkdir(exist_ok=False)
    np.savez_compressed(out/'paired.npz',**arrays)
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print('D-temporal-19',summary['primary'],summary['practical'])


if __name__=='__main__':
    if len(sys.argv)!=3 or not __debug__:
        raise SystemExit('python3 -B time19.py LIFE_RESULTS NEW_RESULTS')
    run(*map(Path,sys.argv[1:]))
