"""Descriptive movement paths and transition cells, no additional tests."""
from pathlib import Path
import csv
import hashlib
import json
import sys
import numpy as np


def describe(cohort,paths,arrays,modes,writer):
    block = {k:arrays[cohort+'_'+k] for k in ('ids','law','motor','loss','forecast',
                                            'initial','final','different','regret')}
    with np.load(paths,allow_pickle=False) as z:
        order = [list(z['names']).index(k) for k in modes]
        action = z['action'][:,:,order].astype(int)
        truth,goal = z['truth'][:,:,order],z['goal']
    costs = np.square(truth-goal[:,:,None,:,None,None,:]).sum(-1)
    actual = np.take_along_axis(costs,action[...,None],axis=-1)[...,0]
    best = costs.min(-1)
    np.testing.assert_array_equal(actual.mean(axis=(3,4)),block['loss'])
    curves = {}
    for j,key in enumerate(modes):
        curves[key] = dict(distance=actual[:,:,j].mean(axis=(0,1,2)).tolist(),
                           choices=np.bincount(action[:,:,j].ravel(),minlength=5).tolist(),
                           suboptimal=(actual[:,:,j]>best[:,:,j]).sum(axis=(0,1,2)).tolist())
    law,angle = block['law'],block['motor']
    shift,turn = law[:,1:]!=law[:,:-1],angle[:,1:]!=angle[:,:-1]
    stale = modes.index('stale')
    cells = {}
    for c in (0,1):
        for d in (0,1):
            where = (shift==c)&(turn==d)
            rec = dict(decisions=int(where.sum()),lines=int(where.any(axis=1).sum()))
            if where.any():
                for label in ('loss','initial','final','forecast'):
                    value = block[label][:,1:,stale]-block[label][:,1:,0]
                    rec[label] = float(value[where].mean())
            cells[f'law_{c}_motor_{d}'] = rec
    assert sum(r['decisions'] for r in cells.values())==384
    for i,(seed,line) in enumerate(block['ids']):
        for t in range(4):
            row = [cohort,int(seed),int(line),t,int(law[i,t]),int(angle[i,t]),
                   int(shift[i,t-1]) if t else '',int(turn[i,t-1]) if t else '']
            for j in range(len(modes)):
                trace = '|'.join(''.join(map(str,seq)) for seq in action[i,t,j])
                row.extend([trace,block['loss'][i,t,j],block['forecast'][i,t,j],
                            block['different'][i,t,j]])
            writer.writerow(row)
    return dict(trajectories=curves,stale_minus_full=cells)


def run(root,results,out):
    summary = json.loads((results/'summary.json').read_text())
    out.mkdir(exist_ok=False)
    report = {}
    with np.load(results/'paired.npz',allow_pickle=False) as p, \
            (out/'cases.csv').open('w',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        modes = summary['modes']
        writer.writerow(['set','seed','line','decision','law','motor','law_changed','motor_changed']+
                        [mode+'_'+k for mode in modes for k in ('actions','loss','forecast','different')])
        for name in ('test','confirm'):
            path = root/(name+'-moves.npz')
            assert hashlib.sha256(path.read_bytes()).hexdigest()==summary['inputs'][path.name]
            report[name] = describe(name,path,p,modes,writer)
    (out/'diagnostic.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('Exported 1024 decisions and 98304 movement commands for both cohorts.')


if __name__=='__main__':
    if len(sys.argv)!=4 or not __debug__:
        raise SystemExit('python3 -B diagnostic19.py LIFE_RESULTS OWN_RESULTS NEW_DIRECTORY')
    run(*map(Path,sys.argv[1:]))
