"""One record per observed decision plus per-life and per-series ledgers."""
import csv
import gzip
import io
from pathlib import Path
import sys
import numpy as np


WORLDS = ('HLH','HLL','HHH')
ROUTES = ('keep','read','self','reverse','quiet')
LINES = ['panel','seed','line','world','width']
CASES = LINES+['t','cause','high','honest','cue','slots_before','previous','q','action','J',
              'free_q','gain_now','changed_correction','missed','best_now','regret_now']
LIVES = LINES+list(ROUTES)+['used','last_paid','changes','MSE','J','J_self','J_reverse','J_quiet']
GROUPS = ['panel','seed','world','lives',*ROUTES,'all_spent','no_purchases','one_type',
          'probe_fees','J','J_self','J_reverse','J_quiet']


def rows(name,d,v,case,life,group):
    q = v['route']
    action = d['action'][...,0]
    prev = np.roll(action,1,axis=-1)
    prev[...,0] = 0
    before = np.zeros_like(q)
    before[...,1:] = np.cumsum(q>=2,axis=-1)[...,:-1]
    J = d['J'][...,0]
    for i,w in np.ndindex(q.shape[:2]):
        ident = name,*d['seeds'][i],WORLDS[w],d['width'][i]
        j = i,w
        slots = np.flatnonzero(q[j]>=2)
        changes = int((prev[j]!=action[j]).sum())
        mse = d['loss'][i,np.arange(q.shape[2]),action[j]]
        life.writerow([*ident,*v['freq'][j],len(slots),slots[-1] if len(slots) else -1,changes,
                       mse.mean(),J[j].mean(),*v['fixed'][j].mean(0)])
        for t in range(q.shape[2]):
            k = i,w,t
            case.writerow([*ident,t,d['cause'][i,t],int(d['high'][k]),int(d['honest'][k]),
                           d['cue'][k],16-before[k],prev[k],q[k],action[k],J[k],
                           v['free'][k],v['gain'][k],int(v['changed'][k]),int(v['missed'][k]),
                           v['oracle'][k],v['regret'][k]])
    for seed in np.unique(d['seeds'][:,0]):
        i = d['seeds'][:,0]==seed
        for w,world in enumerate(WORLDS):
            freq = v['freq'][i,w]
            spent = freq[:,2:].sum(1)
            distinct = (freq[:,2:]>0).sum(1)
            group.writerow([name,seed,world,i.sum(),*freq.sum(0),(spent==16).sum(),
                            (spent==0).sum(),(distinct==1).sum(),.0006*spent.sum(),
                            J[i,w].mean(),*v['fixed'][i,w].mean((0,1))])


def writer(handle,header):
    z = csv.writer(handle,lineterminator='\n')
    z.writerow(header)
    return z


def run(root,results,out):
    out.mkdir(exist_ok=False)
    with (out/'lives.csv').open('w',newline='',encoding='utf-8') as li, \
         (out/'series.csv').open('w',newline='',encoding='utf-8') as gr, \
         np.load(results/'paired.npz',allow_pickle=False) as archive:
        life,group = writer(li,LIVES),writer(gr,GROUPS)
        for part in ('test','confirm'):
            v = {k[len(part)+1:]:archive[k] for k in archive if k.startswith(part+'_')}
            with np.load(root/(part+'.npz'),allow_pickle=False) as data, \
                 (out/(part+'.csv.gz')).open('wb') as f, \
                 gzip.GzipFile(filename='',mode='wb',fileobj=f,mtime=0) as zipped, \
                 io.TextIOWrapper(zipped,encoding='utf-8',newline='') as sink:
                d = dict(data)
                np.testing.assert_array_equal(v['seeds'],d['seeds'])
                np.testing.assert_array_equal(v['route'],d['route'][...,0])
                rows(part,d,v,writer(sink,CASES),life,group)


if __name__=='__main__':
    if len(sys.argv)!=4 or not __debug__:
        raise SystemExit('python3 -B export21.py LIFE_RESULTS ROUTE_RESULTS NEW_DIR')
    run(*map(Path,sys.argv[1:]))
