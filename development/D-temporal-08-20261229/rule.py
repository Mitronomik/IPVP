"""Post-hoc control. Fixed two-stratum rule on the last 12 purchases. No fitting."""
import json
from pathlib import Path
import sys
import numpy as np


def play(d, j, change):
    paid = d['buy']
    low = d['confidence']<.75
    role = (d['start'][:,None]+(change & (np.arange(192)>=d['S'][:,None])))%2
    hist = np.zeros((len(paid),12),int)
    act = np.full(paid.shape,-1,np.int8)
    for t in range(192):
        i = np.flatnonzero(paid[:,t])
        diff = hist[i].sum(1)
        a = np.where(diff==0,d['coin'][i,t],diff<0)
        act[i,t] = a
        correct = np.where(a==role[i,t],d['A'][j,i,t],d['B'][j,i,t])==d['phase'][i,t]
        evidence = (1-2*a)*(2*low[i,t]-1)*(4*correct-3)
        hist[i,:-1] = hist[i,1:]
        hist[i,-1] = evidence
    full = d['action'][j,int(change),0]
    def hits(x):
        tip = np.where(x==role,d['A'][j],d['B'][j])
        return np.where(low & paid,tip,d['L'])==d['phase']
    ok = hits(act)
    diff = hits(full).mean()-ok.mean()
    chosen = act==role
    offset = np.arange(192)-d['S'][:,None]
    return act,dict(paid_final=ok[paid].mean(),reward=ok.mean()-.15*paid.mean(),
                    rate_A=chosen[paid].mean(),before=chosen[paid&(offset>=-48)&(offset<0)].mean(),
                    early=chosen[paid&(offset>=0)&(offset<16)].mean(),
                    late=chosen[:,144:][paid[:,144:]].mean(),full_minus_rule=diff)


def interval(x):
    m,h = np.mean(x),2.178813*np.std(x,ddof=1)/np.sqrt(13)
    return dict(mean=m,low=m-h,high=m+h)


def main(root,prefix):
    rows,archive = [],{}
    for seed in range(880801,880814):
        with np.load(Path(root)/f'events_{seed}.npz',allow_pickle=False) as z:
            d = dict(z)
        acts = np.full((2,2,64,192),-1,np.int8)
        for j,world in enumerate(('matched','null')):
            for m,mode in enumerate(('stable','change')):
                a,r = play(d,j,bool(m))
                acts[j,m] = a
                rows.append(dict(seed=seed,world=world,mode=mode,**r))
        pre = np.arange(192)<d['S'][:,None]
        np.testing.assert_array_equal(acts[:,0][:,pre],acts[:,1][:,pre])
        archive[str(seed)] = acts
    estimates = {}
    for w in ('matched','null'):
        estimates[w] = {}
        for m in ('stable','change'):
            z = [r for r in rows if r['world']==w and r['mode']==m]
            estimates[w][m] = {k:interval([r[k] for r in z]) for k in z[0] if k not in ('seed','world','mode')}
    with Path(prefix).with_suffix('.npz').open('xb') as f:
        np.savez_compressed(f,**archive)
    with Path(prefix).with_suffix('.json').open('x') as out:
        print(json.dumps(dict(estimates=estimates,lines=rows),indent=2,allow_nan=False),file=out)
    print(estimates['matched']['change'])


if __name__ == '__main__':
    if len(sys.argv)!=3 or not __debug__:
        raise ValueError('python3 rule.py RESULTS OUTPUT_PREFIX')
    main(*sys.argv[1:])
