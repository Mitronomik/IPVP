"""Descriptive decomposition after the registered tests. No policy fitting."""
from pathlib import Path
import csv
import json
import sys
import numpy as np
from audit23 import panel,weighted

LABELS = 'KFGP'
WORLDS = ['AABAAA','AABBBB','AABBBA']
FEE = .00025*(np.arange(4)>0)


def write(writer,row):
    writer.writerow(['' if isinstance(v,float) and not np.isfinite(v) else v for v in row])


def describe(d,table,forced,name):
    a = d['action'][...,0]
    now = weighted(d['truth'])[...,0]+FEE
    h = np.minimum(3,6-np.arange(6))
    future = np.nansum(weighted(d['truth']),axis=-1)+FEE
    future[~d['valid'][...,0,:]] = np.nan
    growth = a==2
    roll = d['valid'][...,0,3]
    assert np.array_equal(np.maximum.accumulate(growth[:,:,:-1],axis=2),roll[:,:,1:]) or (a==3).any()
    winner = np.nanargmin(now,axis=-1)
    best = np.nanargmin(future,axis=-1)
    def by_t(mask):
        return mask.sum(axis=(0,1)).tolist()
    stats = dict(growth=by_t(growth),hold=by_t(a==0),available_P=by_t(roll),
                 lines_with_P=int(roll.any((1,2)).sum()),
                 paths_with_P=int(roll.any(2).sum()),growth_paths=int(growth.any(2).sum()),
                 growth_beats_F_now=by_t(growth&(now[...,2]<now[...,1])),
                 growth_beats_F_with_training=by_t(growth&(future[...,2]<future[...,1])),
                 hold_best_now=by_t((a==0)&(winner==0)),
                 hold_best_with_training=by_t((a==0)&(best==0)),
                 P_best_now=by_t(winner==3),P_best_with_training=by_t(best==3),
                 fixed_vs_full_same_parent=[0]*6)
    for i,b,t in np.ndindex(a.shape):
        k = i,b,t,0
        scores = d['pred'][k][...,:h[t]].sum(-1)-FEE
        chosen = np.nanargmax(scores,axis=1)
        assert a[i,b,t]==chosen[0]
        if chosen[0]!=chosen[1]:
            stats['fixed_vs_full_same_parent'][t] += 1
        costs = d['mac'][k]
        write(table,[name,*d['seeds'][i],WORLDS[b],t,h[t]-1,*d['width'][k][[0,3]],d['previous'][k],
                     LABELS[chosen[0]],LABELS[chosen[1]],LABELS[winner[i,b,t]],LABELS[best[i,b,t]],
                     *now[i,b,t],*future[i,b,t],*scores[0,1:],*scores[1,1:],*costs,
                     costs[np.array([1,2])!=a[i,b,t]].sum()])
    trial = weighted(d['trial'])+FEE
    actual = weighted(d['test_loss'])+.00025*(d['action']>0)
    for i,b in np.ndindex(a.shape[:2]):
        cost = trial[i,b,2,2]-trial[i,b,2,1]
        free = d['action'][i,b,3:,7]
        blocked = d['action'][i,b,3:,8]
        signed = actual[i,b,3:,8]-actual[i,b,3:,7]
        pos = np.flatnonzero(free==3)
        write(forced,[name,*d['seeds'][i],WORLDS[b],cost,int(cost>.00025),*trial[i,b,3],
                      ''.join(LABELS[x] for x in free),''.join(LABELS[x] for x in blocked),
                      pos[0]+3 if len(pos) else '',int(free[0]==3 and 2 not in free[1:]),
                      *signed,signed.mean()])
    return stats


def main(p,out):
    summary = {}
    out.mkdir(exist_ok=True,parents=True)
    with (out/'choices.csv').open('w',newline='') as f,(out/'challenge.csv').open('w',newline='') as g:
        table,forced = [csv.writer(handle,lineterminator='\n') for handle in (f,g)]
        table.writerow(['panel','series','line','world','t','future_steps','n','snapshot_n','snapshot_t',
                        'full','frozen_here','best_now','best_follow']+
                        [key+x for key in ('J_','follow_') for x in LABELS]+
                        [key+x for key in ('score_','frozen_score_') for x in LABELS[1:]]+
                        ['MAC_F','MAC_G','MAC_discarded'])
        forced.writerow(['panel','series','line','world','G_minus_F_t2','damage']+
                         ['J_t3_'+x for x in LABELS]+['challenge','blocked','first_P','sustained',
                         'benefit_t3','benefit_t4','benefit_t5','benefit_mean'])
        for name,base in [('test',233101),('confirm',233201)]:
            summary[name] = describe(panel(p,base),table,forced,name)
    (out/'paths.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
