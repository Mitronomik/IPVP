"""B-depth-17. Evaluate paired continuations of a single growth trial."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.stats import t


def family(rows):
    """Analyze independent line means and adjust two-sided tests within one family."""
    report = {}
    for name,v in rows.items():
        assert v.ndim==1 and len(v)%4==0 and np.isfinite(v).all()
        n = len(v)
        m = float(v.mean()) if np.ptp(v) else float(v[0])
        se = float(v.std(ddof=1)/np.sqrt(n)) if np.ptp(v) else 0.
        half = float(t.ppf(.975,n-1))*se
        p = float(2*t.sf(abs(m)/se,n-1)) if se else float(m==0.)
        series = v.reshape(4,-1).mean(1)
        report[name] = dict(mean=m,low=m-half,high=m+half,p=p,series=series.tolist(),
                            positive=int((v>0).sum()))
    floor = 0.
    for i,row in enumerate(sorted(report.values(),key=lambda z:z['p'])):
        floor = max(floor,min(1.,row['p']*(len(rows)-i)))
        row.update(holm=floor,passed=bool(floor<=.05 and row['low']>0 and
                                         sum(x>0 for x in row['series'])>=3))
    return report


def table(path,rows):
    rows = list(rows)
    with path.open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=rows[0].keys(),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def read(path):
    ids = np.array([(s,i) for s in range(171101,171105) for i in range(32)])
    with np.load(path,allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive['seeds'],ids)
        raw,log,law = (archive[k] for k in ('first','log','law'))
    assert raw.shape==(128,3,2,4,4) and log.shape==(128,9,5,16)
    assert law.shape==(128,5) and np.isin(law,[0,1]).all()
    assert np.isfinite(raw).all() and (raw>=0.).all() and np.isfinite(log).all()
    n = 3+3*(ids[:,1]%2)
    assert (log[:,:,0,0]==n[:,None]).all()
    before = log[:,6,0,3]
    after = log[:,0,0,3]
    assert np.isin([before,after],[0,1]).all()
    assert (log[:,[0,1],0,2]==2).all() and (log[:,1,0,3]==after).all()
    assert (log[:,6,0,2]==before).all()
    before,after = before.astype(int),after.astype(int)
    # The panel charges the same 12k for memory on all initial forks.
    widths = n[:,None]+np.array([0,3])
    u = widths*(widths+6)
    fee = 1360*u.sum(1)+240*u[:,0]
    overhead = np.zeros((128,3,1,4),int)
    overhead[...,0] = 12000
    overhead[:,1:,0,0] += fee[:,None]
    unit = 1200*u[:,None,:,None]
    updates = (810000-overhead)//unit
    np.testing.assert_array_equal(raw[...,3],updates)
    np.testing.assert_array_equal(raw[...,2],overhead+updates*unit+120000)
    for branch,mode,act in [(0,6,before),(1,1,after),(2,0,after)]:
        row = raw[np.arange(len(ids)),branch,act,0]
        record = log[:,mode,0]
        np.testing.assert_allclose(row[:,:2],record[:,9:11],rtol=0,atol=1.e-12)
        np.testing.assert_array_equal(row[:,3],record[:,12])
        np.testing.assert_array_equal(row[:,2],record[:,11]-record[:,15]+12000)
    return ids,n,law[:,0],before,after,raw


def effects(raw,before,after):
    loss = .8*raw[...,0]+.2*raw[...,1]+5.e-10*raw[...,2]
    i = np.arange(len(before))
    free,reset,keep = (loss[i,b,after] for b in range(3))
    direct = loss[i,0,before]
    gain = reset-keep
    c = raw[i,1,after]-raw[i,2,after]
    by_time = dict(fixed_F=loss[:,1,0]-loss[:,2,0],fixed_G=loss[:,1,1]-loss[:,2,1],
                   carry=gain,contrib_F=gain*(after==0)[:,None],contrib_G=gain*(after==1)[:,None],
                   current=.8*c[...,0],old=.2*c[...,1],expense=5.e-10*c[...,2],
                   switch=direct-free,trial=free-reset,vs_direct=direct-keep,
                   vs_fixed=loss[:,0,0]-keep,inherit_loss=keep)
    np.testing.assert_allclose(gain,by_time['contrib_F']+by_time['contrib_G'],atol=1.e-14,rtol=0)
    np.testing.assert_allclose(gain,by_time['current']+by_time['old']+by_time['expense'],atol=1.e-14,rtol=0)
    np.testing.assert_allclose(by_time['vs_direct'],by_time['switch']+by_time['trial']+gain,
                               atol=1.e-14,rtol=0)
    lines = {k:v.mean(1) for k,v in by_time.items()}
    lines['late'] = gain[:,-1]
    old = {k:float(raw[i,stage,choice,3,1].mean())
           for k,stage,choice in [('inherit',2,after),('reset',1,after),('direct',0,before)]}
    old['passed'] = old['inherit']<=1.05*min(old['reset'],old['direct'])
    return by_time,lines,old


def summarize(lines,old,before,after):
    main = family({k:lines[k] for k in ('fixed_F','fixed_G','carry','late')})
    controls = family({k:lines[k] for k in ('vs_direct','vs_fixed')})
    primary = all(r['passed'] for r in main.values())
    practical = primary and old['passed'] and all(r['passed'] for r in controls.values())
    return dict(primary=primary,practical=practical,main=main,controls=controls,
                old=old,means={k:float(v.mean()) for k,v in lines.items()},
                transitions=np.bincount(2*before+after,minlength=4).reshape(2,2).tolist())


def trajectory(curves,width,law,after):
    # F/G subgroups reflect the action observed after the trial.
    groups = dict(all=np.ones(len(law),bool),width3=width==3,width6=width==6,
                  law0=law==0,law1=law==1,chosen_F=after==0,chosen_G=after==1)
    for name,mask in groups.items():
        n = int(mask.sum())
        if not n:
            continue
        for g in range(4):
            gain = curves['carry'][mask,g]
            yield dict(group=name,generation=g+1,n=n,wins=int((gain>0).sum()),
                       losses=int((gain<0).sum()),**{k:v[mask,g].mean() for k,v in curves.items()})


def run(root,out):
    if not __debug__:
        raise RuntimeError('Assertions required')
    source = root/'test.npz'
    ids,width,law,before,after,raw = read(source)
    curves,lines,old = effects(raw,before,after)
    report = summarize(lines,old,before,after)
    report['input_sha256'] = hashlib.sha256(source.read_bytes()).hexdigest()
    out.mkdir(exist_ok=False)
    np.savez_compressed(out/'effects.npz',ids=ids,width=width,law=law,before=before,after=after,**curves)
    table(out/'trajectory.csv',trajectory(curves,width,law,after))
    table(out/'lines.csv',(dict(source=s,line=j,width=width[i],law=law[i],before=before[i],after=after[i],
                               **{k:v[i] for k,v in lines.items()}) for i,(s,j) in enumerate(ids)))
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('B-depth-17',report['primary'],report['practical'])


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('life_results',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    run(args.life_results,args.output)
