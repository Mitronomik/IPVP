"""D-temporal-17. Evaluate paired histories of continuing RNN policies."""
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


MODES = ('full','blank','shuffle','direct','fixed')
COLUMNS = [0,2,3,6,7]
GAPS = (1,4)
CELLS = ('short_same','short_change','long_same','long_change')


def validate(ids,law,gap,log):
    np.testing.assert_array_equal(ids,[(j,k) for j in range(171101,171105) for k in range(32)])
    assert law.shape==gap.shape==(128,5) and np.isin(law,[0,1]).all()
    assert ids.dtype==law.dtype==gap.dtype==np.int64
    assert (gap[:,0]==0).all() and np.isin(gap[:,1:],GAPS).all()
    cell = 2*(gap[:,1:]==4)+(law[:,1:]!=law[:,:-1])
    np.testing.assert_array_equal(np.sort(cell,axis=1),np.broadcast_to(np.arange(4),cell.shape))
    assert log.dtype==np.float64 and log.shape==(128,5,5,16) and np.isfinite(log).all()
    counts = log[...,[0,1,2,3,4,5,6,11,12,13,14,15]]
    assert (counts==np.floor(counts)).all() and (log[...,9:]>=0).all()
    n,end,arm,action,write,key,value = np.moveaxis(log[...,:7].astype(int),-1,0)
    assert (n[:,:,0]==(3+3*(ids[:,1]%2))[:,None]).all()
    assert np.isin(n,[3,6,9,12]).all() and np.isin(arm,[0,1,2]).all()
    assert np.isin(action,[0,1]).all() and (action[arm!=2]==arm[arm!=2]).all()
    assert (end==n+3*action).all() and (n[:,:,1:]==end[:,:,:-1]).all()
    assert (arm[n==12]==0).all() and (arm[:,:3,0]==2).all()
    assert (arm[:,3:]!=2).all() and (arm[:,4]==0).all()
    assert np.isin(write,[0,1]).all() and not write[:,:,-1].any() and not write[:,[1,4]].any()
    assert ((key==-1)==(value==-1)).all()
    for pos in range(5):
        history = write[:,:,:pos].sum(-1)
        for src in (key[:,:,pos],value[:,:,pos]):
            assert ((src==-1)==(history==0)).all()
            assert ((src>=-1)&(src<pos)).all()
            i,j = np.nonzero(src>=0)
            assert write[i,j,src[i,j]].all()
        changed = key[:,:,pos]!=value[:,:,pos]
        assert not changed[:,[0,1,3,4]].any()
        assert (changed[:,2]==(history[:,2]>=2)).all()
    # Charge actual requests, only completed memory transactions, and whole updates.
    u = n*(n+6)
    trial = (1360*(u+(n+3)*(n+9))+240*u)*(arm==2)
    extra = 1200*u*gap[:,None,:]
    memory = 4000*(key>=0)+8000*write
    reserve = np.array([12000,0,12000,12000,0])[None,:,None]
    unit = 1200*end*(end+6)
    steps = (810000-reserve-trial)//unit
    total = 120000+extra+trial+steps*unit+memory
    assert (steps>0).all() and (memory<=reserve).all()
    expected = np.stack((total,steps,trial,extra,memory),axis=-1)
    np.testing.assert_array_equal(log[...,11:],expected)
    return cell


def extract(path):
    with np.load(path,allow_pickle=False) as archive:
        ids,law,gap = [archive[k] for k in ('seeds','law','gap')]
        raw = archive['log']
        assert raw.shape==(128,9,5,16)
    return organize(ids,law,gap,raw[:,COLUMNS])


def organize(ids,law,gap,log):
    cell = validate(ids,law,gap,log)
    slot = np.argsort(cell,axis=1)+1
    line = np.arange(len(ids))[:,None]
    rows = log.swapaxes(1,2)[line,slot]
    loss = .8*rows[...,9]+.2*rows[...,10]+5.e-10*rows[...,11]
    return dict(ids=ids,slot=slot,law=law[line,slot],rows=rows,loss=loss)


def profile(rows,loss):
    return dict(loss=float(loss.mean()),current=float(rows[...,9].mean()),
                old=float(rows[...,10].mean()),mac=float(rows[...,11].mean()),
                trials=int((rows[...,2]==2).sum()),growth=int(rows[...,3].sum()),
                writes=int(rows[...,4].sum()),reads=int((rows[...,5]>=0).sum()),
                displaced=int((rows[...,5]!=rows[...,6]).sum()))


def report(ids,slot,law,rows,loss):
    means = loss.reshape(len(ids),2,2,len(MODES)).mean(2)
    gain = means[:,:,1:]-means[:,:,[0]]
    main,controls,coverage,guard = {},{},{},{}
    for t,name in enumerate(('short','long')):
        x = rows[:,2*t:2*t+2]
        coverage[name+'_read'] = int((x[:,:,0,5]>=0).any(1).sum())
        coverage[name+'_displaced'] = int((x[:,:,2,5]!=x[:,:,2,6]).any(1).sum())
        guard[name] = bool(x[:,:,0,10].mean()<=1.05*x[:,:,4,10].mean())
        for j in range(1,len(MODES)):
            k = name+'_'+MODES[j]
            stat = paired(gain[:,t,j-1],ids[:,0])
            if j<3:
                main[k] = stat
                diff = x[:,:,0,2:4]!=x[:,:,j,2:4]
                coverage[k] = int(diff.any(axis=(1,2)).sum())
            else:
                controls[k] = stat
    primary = holm(main) and min(coverage.values())>=12
    practical = holm(controls) and primary and all(guard.values())
    panels = {label:{method:profile(rows[:,c,j],loss[:,c,j])
                     for j,method in enumerate(MODES)} for c,label in enumerate(CELLS)}
    change = {method:float((gain[:,1,j]-gain[:,0,j]).mean())
              for j,method in enumerate(MODES[1:])}
    summary = dict(primary=primary,practical=practical,main=main,controls=controls,
                   coverage=coverage,guard=guard,panels=panels,long_minus_short=change,
                   modes=MODES,cells=CELLS)
    return summary,dict(ids=ids,slot=slot,law=law,loss=loss,gain=gain)


def run(root,out):
    path = root/'test.npz'
    summary,arrays = report(**extract(path))
    summary['inputs'] = {path.name:digest(path)}
    out.mkdir(exist_ok=False)
    np.savez_compressed(out/'paired.npz',**arrays)
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print('D-temporal-17',summary['primary'],summary['practical'])


if __name__=='__main__':
    if len(sys.argv)!=3 or not __debug__:
        raise SystemExit('python3 -B time17.py LIFE_RESULTS NEW_RESULTS')
    run(*map(Path,sys.argv[1:]))
