"""Descriptive release table from the audited line contrasts. No new tests."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np


def terms(ledger):
    return ledger[...,:3].mean(axis=-2)*np.array([.8,.2,5.e-10])


def breakdown(x):
    means = x.mean(axis=(0,1))
    return dict(current=float(means[0]),old=float(means[1]),mac=float(means[2]),
                total=float(means.sum()))


def transitions(a,b,selected):
    table = np.zeros((3,3),int)
    for x,y in zip(a[selected],b[selected],strict=True):
        table[int(x),int(y)] += 1
    return table.tolist()


def describe(name,z,summary,paired,writer):
    order = [list(z['modes']).index(p) for p in summary['modes']]
    log = z['log'][:,order]
    ledger = z['ledger'][:,order]
    valid = z['local_valid']
    age = paired[name+'_age']
    loss = paired[name+'_loss']
    delta = paired[name+'_gain']
    aim = z['local_action']
    local = paired[name+'_local_loss']
    enabled = valid & (log[:,0,:,2]<9)
    altered = enabled & (aim[:,:,0]!=aim[:,:,1]).any(axis=-1)
    per = terms(ledger)
    masked = terms(z['local'])
    reports = {}
    for j,key in enumerate(summary['contrasts']):
        if key=='mask':
            diff = masked[:,:,1]-masked[:,:,0]
        else:
            diff = per[:,summary['modes'].index(key)]-per[:,0]
        np.testing.assert_allclose(diff.sum(axis=-1),delta[:,j],atol=1.e-14,rtol=1.e-12)
        reports[key] = breakdown(diff)
        family = 'main' if j<4 else 'controls'
        np.testing.assert_allclose(reports[key]['total'],summary[name][family][key]['mean'],
                                   atol=1.e-14,rtol=1.e-12)
    prev = np.maximum(0,np.arange(4)[None,:]-age)
    law = z['law']
    match = np.take_along_axis(law,prev,axis=1)==law
    by_age = {}
    for k in (1,2,3):
        at = age==k
        by_age[str(k)] = dict(events=int(at.sum()),eligible=int((at&enabled).sum()),
                              changed=int((at&altered).sum()),same_law=int((at&match).sum()))
    assert int(altered.sum())==summary[name]['changed']['mask']['events']
    active = np.where(log[:,0,:,0]==2,np.arange(4),4).min(axis=1)
    for i,(seed,line) in enumerate(z['seeds']):
        for d in range(4):
            row = [name,int(seed),int(line),d,int(law[i,d]),int(log[i,0,d,2])]
            for j in range(len(order)):
                row.extend([*map(int,log[i,j,d,:2]),int(ledger[i,j,d,:,2].sum()),loss[i,j,d]])
            if valid[i,d]:
                row.extend([int(prev[i,d]),int(age[i,d]),int(match[i,d]),int(enabled[i,d]),
                            *map(int,aim[i,d,1]),local[i,d,1]])
            else:
                row.extend(['']*7)
            writer.writerow([*row,delta[i,3,d]])
    paths = {}
    for i,d in zip(*np.where(altered),strict=True):
        (r,a),(s,b) = aim[i,d]
        key = f'{r}-{a} to {s}-{b}'
        paths.setdefault(key,[]).append(float(delta[i,3,d]))
    portions = {k:dict(n=len(v),positive=sum(x>0 for x in v),share=sum(v)/valid.size)
                for k,v in paths.items()}
    np.testing.assert_allclose(sum(r['share'] for r in portions.values()),
                               reports['mask']['total'],atol=1.e-14)
    blank = transitions(log[:,0,:,0],log[:,1,:,0],np.ones_like(valid))
    return dict(mask_changes=portions,full_to_blank=blank,
                components=reports,ages=by_age,first_trial=np.bincount(active,minlength=5).tolist(),
                routes=transitions(aim[:,:,0,0],aim[:,:,1,0],enabled),
                actions=[r[:2] for r in transitions(aim[:,:,0,1],aim[:,:,1,1],enabled)[:2]])


def run(root,results,out):
    summary = json.loads((results/'summary.json').read_text())
    out.mkdir(exist_ok=False)
    report = {}
    with np.load(results/'paired.npz',allow_pickle=False) as p, \
            (out/'cases.csv').open('w',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(['set','seed','line','decision','law','width_full']+
                        [mode+'_'+k for mode in summary['modes'] for k in ('route','act','mac','loss')]+
                        ['probe_at','age','same_law','eligible','mask_route','mask_act',
                         'mask_loss','mask_gain'])
        for name in ('test','confirm'):
            path = root/(name+'.npz')
            assert hashlib.sha256(path.read_bytes()).hexdigest()==summary['inputs'][path.name]
            with np.load(path,allow_pickle=False) as z:
                report[name] = describe(name,z,summary,p,writer)
    (out/'diagnostic.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('Exported 1024 decisions. All loss components agree with paired results.')


if __name__=='__main__':
    if len(sys.argv)!=4 or not __debug__:
        raise SystemExit('python3 -B diagnostic18.py LIFE_RESULTS OWN_RESULTS NEW_DIRECTORY')
    run(*map(Path,sys.argv[1:]))
