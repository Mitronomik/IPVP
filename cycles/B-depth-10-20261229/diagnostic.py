"""Descriptive diagnostics chosen after the experiment. No threshold selection."""
from pathlib import Path
import json
import sys
import numpy as np


def ci(z):
    x = np.asarray(z)
    assert x.shape==(13,)
    hw = x.std(ddof=1)*2.178813/(13**.5)
    return dict(mean=float(x.mean()),low=float(x.mean()-hw),high=float(x.mean()+hw))


def report(root):
    prices = np.array([.005,.030,.080])
    quota = np.array([0,1,1,2])
    diagnostics = {}
    for cal,prefix,ix,other in [('source','adaptive',0,1),('local','local',8,9)]:
        rows = []
        for seed in range(50001,50014):
            with np.load(root/f'cal{seed}.npz',allow_pickle=False) as z:
                s,a,p,y = [z[cal+'_'+k] for k in ('score','forced','p','y')]
                b = z['bias'][ix//4]
                common = z['bias'][ix//4+1]
            extra = s<=0
            cost = quota[a]*prices
            delta = (p[:,0:1].astype(float)-y[:,None])**2-(np.take_along_axis(p,a,axis=1).astype(float)-y[:,None])**2
            # One mandatory exploratory first purchase replaces the split decision when s<=0.
            charge = cost+.010*4*15/288
            row = dict(seed=seed,low=b[0],mid=b[1],high=b[2],common=common[0],
                       probes=int(a.size),actions=int(quota[a].sum()),billed=float(cost.sum()),
                       added_payments=int(extra.sum()),added_actions=int(quota[a][extra].sum()),
                       added_fees=charge[extra].sum(),error_saved=delta[extra].sum(),
                       regret=(charge[extra]-delta[extra]).sum())
            for panel in ('held','base','new'):
                with np.load(root/f'line{seed}.npz',allow_pickle=False) as z:
                    p,y,a = [z[panel+'_'+k] for k in ('p','y','choices')]
                pred = p[np.arange(len(y))[:,None,None],a].astype(float)
                v = .24-(pred-y[:,None,None])**2-quota[a]*prices[None,:,None]-(13+15*(a>0))*4/28800
                for kind,col in [('specific',ix),('global',other)]:
                    rel = v[:,:,col]-v[:,:,2]
                    row[panel+'_'+kind+'_gain'] = rel.mean()
                    row[panel+'_'+kind+'_high'] = rel[:,2].mean()
                    row[panel+'_'+kind+'_after_trials'] = rel.sum()-row['regret']
                row[panel+'_vs_local'] = (v[:,:,ix]-v[:,:,8]).mean()
            rows.append(row)
        means = {k:ci([r[k] for r in rows]) for k in rows[0] if k!='seed'}
        amortize = {}
        for kind in ('specific','global'):
            gain = means['held_'+kind+'_gain']['mean']
            amortize[kind] = float(means['regret']['mean']/gain) if gain>0 else None
        diagnostics[prefix] = dict(estimates=means,illustrative_break_even_cases=amortize,lines=rows)
    return diagnostics


if __name__=='__main__':
    print(json.dumps(report(Path(sys.argv[1])),indent=2,allow_nan=False))
