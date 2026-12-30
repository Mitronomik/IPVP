"""Descriptive action audit, including counterfactual costs on the same parent."""
import csv
import json
from pathlib import Path
import sys
import numpy as np


def write(root,dest):
    summary = json.loads((root/'summary.json').read_text())
    with (dest/'modes.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['panel','mode','J','accuracy_on_faults','mean_independent','hold_fraction'])
        for part in ('test','confirm'):
            r = summary[part]
            for k,v in r['J'].items():
                writer.writerow([part,k,v,r['accuracy'][k],r['buys'][k],r['defer'][k]])
    rows = []
    for part in ('test','confirm'):
        with np.load(root/(part+'.npz'),allow_pickle=False) as data:
            d = dict(data)
        q,r,a = (d[k][...,0] for k in ('check','route','action'))
        prev = np.zeros_like(a)
        prev[:,:,1:] = a[:,:,:-1]
        answer = np.take_along_axis(d['answer'],q[...,None],axis=-1)[...,0]
        labels = np.stack((d['cue'],d['sensor'],answer),-1)
        menu = np.where(labels==0,d['loc'][...,None]+1,6+labels)
        available = np.concatenate((prev[...,None],menu),-1)
        cost = np.take_along_axis(d['loss'],available,axis=3)+.00025*(available!=prev[...,None])
        chosen = np.take_along_axis(cost,r[...,None],axis=3)[...,0]
        np.testing.assert_allclose(chosen+.0012,d['J'][...,0],rtol=0.,atol=2e-15)
        missed = (r==0)&(chosen>cost.min(3)+1e-14)
        harmful = (r!=0)&(chosen>cost[...,0]+1e-14)
        # Would the strongest non-hold recommendation have changed anything?
        best = d['cost'][...,1:].argmin(3)
        forced = np.take_along_axis(menu,best[...,None],axis=3)[...,0]
        avoided = (r==0)&(forced!=prev)
        gain = np.take_along_axis(cost[...,1:],best[...,None],axis=3)[...,0]-chosen
        for g in range(-1,6):
            mask = np.broadcast_to(np.ones(12,bool) if g<0 else np.arange(12)//2==g,a.shape[:2])
            rows.append(dict(panel=part,group='all' if g<0 else ['stable','memory','sensor','physical','MS','SM'][g],
                             choices=a[mask].size,explicit_hold=int((r[mask]==0).sum()),
                             hold_differs_from_forced=int(avoided[mask].sum()),
                             prevented_harm=int((gain[mask]>1e-14).sum()),
                             prevented_benefit=int((gain[mask]<-1e-14).sum()),
                             mean_net_gain_over_local_forced=gain[mask].mean(),
                             missed_any_better=int(missed[mask].sum()),harmful_update=int(harmful[mask].sum()),
                             missed_sum=(chosen-cost.min(3))[mask][missed[mask]].sum(),
                             harm_sum=(chosen-cost[...,0])[mask][harmful[mask]].sum()))
    with (dest/'deferral.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    write(Path(sys.argv[1]),Path(sys.argv[2]))
