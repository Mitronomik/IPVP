"""Descriptive event profiles after D-temporal-20, no extra pass criteria."""
import csv
import json
from pathlib import Path
import sys
import numpy as np


def describe(mask,cause,previous,answer,action,price,right):
    if not mask.any():
        return dict(events=0)
    old = previous[mask,None]
    choice = answer[mask]
    selected = action[mask]
    changed = selected[:,0]!=selected[:,2]
    delta = price[mask][:,2]-price[mask][:,0]
    new = cause[mask,None]
    prior = (choice==old).sum(0).tolist() if (old>=0).all() else None
    return dict(events=int(mask.sum()),previous_type=prior,correct=(choice==new).sum(0).tolist(),
                exact_repair=(selected==right[mask,None]).sum(0).tolist(),
                declines=(selected==0).sum(0).tolist(),action_changes=int(changed.sum()),
                full_better=int((delta>0).sum()),full_worse=int((delta<0).sum()),
                J_gain=float(delta.mean()))


def export(life_root,source,out):
    summary = {}
    with np.load(source/'paired.npz',allow_pickle=False) as arrays, (out/'cases.csv').open('x') as stream:
        writer = csv.writer(stream,lineterminator='\n')
        modes = ['full','stale','nohistory']
        writer.writerow(['panel','seed','line','twin','time','transition','type','previous','q','repair_key']
                        +[p+'_'+k for p in modes for k in ('diagnosis','confidence','action','J')])
        for key in ('test','confirm'):
            def get(field):
                return arrays[key+'_'+field]
            y,kind = get('cause'),get('kind')
            estimate,choice,price = get('guess'),get('action'),get('J')
            route,conf,ids = get('route'),get('confidence'),get('ids')
            old = np.full(y.shape,-1,int)
            old[:,:,1:] = y[:,:,:-1]
            with np.load(life_root/(key+'.npz'),allow_pickle=False) as life:
                true_action = np.where(y==0,life['target'][:,None,:]+1,y+6)
            phase = np.broadcast_to(np.arange(4),y.shape).copy()
            phase[:,:,3] += kind[:,None]
            labels = ['first','repeat','switch','return','keep','third']
            summary[key] = {}
            for j,label in enumerate(labels):
                groups = dict(all=phase==j)
                groups.update({p:(phase==j)&(y==k) for k,p in enumerate(('self','motor','world'))})
                groups.update({'q'+str(k):(phase==j)&(route==k) for k in range(4)})
                summary[key][label] = {p:describe(v,y,old,estimate,choice,price,true_action)
                                       for p,v in groups.items()}
            for i,h,t in np.ndindex(y.shape):
                datum = [key,*ids[i],h,t,labels[phase[i,h,t]],y[i,h,t],
                         old[i,h,t] if t else '',route[i,h,t],true_action[i,h,t]]
                for j in range(len(modes)):
                    idx = i,h,t,j
                    datum.extend((estimate[idx],round(float(conf[idx]),8),choice[idx],round(float(price[idx]),10)))
                writer.writerow(datum)
    (out/'diagnostic.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    if len(sys.argv)!=4:
        raise SystemExit('python3 -B diagnostic20.py LIFE_RESULTS OWN_RESULTS OWN_DIRECTORY')
    export(*map(Path,sys.argv[1:]))
