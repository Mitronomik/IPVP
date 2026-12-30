"""Post hoc table of Full choices and context-specific opportunity costs."""
from pathlib import Path
import csv
import json
import sys
import numpy as np
from audit22 import panel,weighted

LABELS = 'KFGP'
WORLDS = ['AABAAA','AABBBB','AABBBA']


def detail(d,w):
    actual = weighted(d['truth'])[...,0]+.00025*(np.arange(4)>0)
    small = weighted(d['small'][...,0,:,:])
    thresholds = np.nanargmin(small+float(w)*(np.arange(4)>0),axis=-1)
    choices = d['action'][...,0]
    best = np.nanargmin(actual,axis=-1)
    taken = np.take_along_axis(actual,choices[...,None],axis=-1)[...,0]
    regret = taken-np.nanmin(actual,axis=-1)
    delta = np.take_along_axis(actual,thresholds[...,None],axis=-1)[...,0]-taken
    result = {
        'chosen_by_best':[[int(((choices==i)&(best==j)).sum()) for j in range(4)] for i in range(4)],
        'P_available':int(d['valid'][...,0,3].sum()),
        'P_strictly_best':int((actual[...,3]<np.nanmin(actual[...,:3],axis=-1)).sum()),
        'G_over_F_when_G':float(np.mean((actual[...,1]-actual[...,2])[choices==2])),
        'mean_hindsight_regret':float(regret.mean()),
        'G_fraction_of_regret':float(regret[choices==2].sum()/regret.sum()),
        'mean_threshold_minus_full_same_parent':float(delta.mean()),
        'threshold_disagrees':int((thresholds!=choices).sum()),
        'first_G_lines':int((choices==2).any((1,2)).sum()),
        'P_events':[],
        'challenge_P_events':[],
    }
    for i,branch,t,j in np.argwhere(d['action']==3):
        if j in (0,5):
            item = dict(series=int(d['seeds'][i,0]),line=int(d['seeds'][i,1]),world=WORLDS[branch],
                        t=int(t),archive=int(d['previous'][i,branch,t,j]))
            result['P_events' if j==0 else 'challenge_P_events'].append(item)
    return result,actual,choices,best,thresholds


def main(p,out):
    summary = {}
    out.mkdir(exist_ok=True,parents=True)
    threshold = np.load(p/'models.npz',allow_pickle=False)['threshold']
    with (out/'choices.csv').open('w',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(['panel','series','line','world','t','n','snapshot_n','snapshot_t','choice',
                         'threshold_same_parent','best_now']+
                        ['J_'+x for x in LABELS]+['score_'+x for x in LABELS[1:]]+
                        ['MAC_F','MAC_G','MAC_discarded'])
        for name,base in [('test',223101),('confirm',223201)]:
            d = panel(p,base)
            result,current,a,best,simple = detail(d,threshold)
            summary[name] = result
            for i,b,t in np.ndindex(a.shape):
                k = i,b,t,0
                scores = d['pred'][k][1:,:min(6-t,3)].sum(1)-.00025
                costs = d['mac'][k]
                row = [name,*d['seeds'][i],WORLDS[b],t,*d['width'][k][[0,3]],d['previous'][k],
                       LABELS[a[i,b,t]],LABELS[simple[i,b,t]],LABELS[best[i,b,t]],
                       *current[i,b,t],*scores,*costs,costs[np.array([1,2])!=a[i,b,t]].sum()]
                writer.writerow(['' if isinstance(v,float) and not np.isfinite(v) else v for v in row])
    (out/'paths.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
