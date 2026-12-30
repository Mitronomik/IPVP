"""Descriptive decomposition after the registered tests. No policy fitting."""
from pathlib import Path
import csv
import json
import sys
import numpy as np
from audit24 import panel,weighted,inputs,read,predict

LABELS = 'KFGP'
WORLDS = ['AABAAAAA','AABBBBBB','AABBBAAA']
FEE = .00025*(np.arange(4)>0)


def write(writer,row):
    writer.writerow(['' if isinstance(v,float) and not np.isfinite(v) else v for v in row])


def describe(d,table,forced,name):
    a = d['action'][...,0]
    now = weighted(d['truth'])[...,0]+FEE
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
                 initial_snapshot=by_t(roll&(d['previous'][...,0]==-1)),
                 short_vs_full_same_parent=[0]*6,mean_vs_full_same_parent=[0]*6)
    for i,b,t in np.ndindex(a.shape):
        k = i,b,t,0
        scores = d['pred'][k].sum(-1)-FEE
        other = d['mean_pred'][i,b,t].sum(-1)-FEE
        short = d['pred'][k][...,:min(6-t,3)].sum(-1)-FEE
        chosen,alt,trunc = (np.nanargmax(q) for q in (scores,other,short))
        assert a[i,b,t]==chosen
        if chosen!=alt:
            stats['mean_vs_full_same_parent'][t] += 1
        if chosen!=trunc:
            stats['short_vs_full_same_parent'][t] += 1
        costs = d['mac'][k]
        q = future[i,b,t]
        estimate = weighted(d['reports'][k])
        err = np.nanmean(abs(estimate-weighted(d['truth'][i,b,t])[...,0]),axis=-1)
        write(table,[name,*d['seeds'][i],WORLDS[b],t,2,*d['width'][k][[0,3]],d['previous'][k],
                     d['bad'][i,b,t],d['source'][k],*d['gate'][k],*err,
                     LABELS[chosen],LABELS[alt],LABELS[trunc],LABELS[winner[i,b,t]],LABELS[best[i,b,t]],
                     q[chosen]-np.nanmin(q),q[alt]-np.nanmin(q),*now[i,b,t],*q,*scores[1:],*other[1:],
                     *costs,costs[np.array([1,2])!=a[i,b,t]].sum()])
    trial = weighted(d['trial'])+FEE
    actual = weighted(d['test_loss'])+.00025*np.pad(d['action']>0,((0,0),(0,0),(0,2),(0,0)),constant_values=True)
    for i,b in np.ndindex(a.shape[:2]):
        cost = trial[i,b,2,2]-trial[i,b,2,1]
        free = d['action'][i,b,3:,9]
        blocked = d['action'][i,b,3:,10]
        signed = actual[i,b,3:,10]-actual[i,b,3:,9]
        pos = np.flatnonzero(free==3)
        write(forced,[name,*d['seeds'][i],WORLDS[b],cost,int(cost>.00025),*trial[i,b,3],
                      ''.join(LABELS[x] for x in free),''.join(LABELS[x] for x in blocked),
                      pos[0]+3 if len(pos) else '',int(free[0]==3 and 2 not in free[1:]),
                      *signed,signed.mean()])
    return stats


def counterfactual(d,weights):
    # Diagnostic only. Hold the installed parents and both reports fixed.
    # No new episodes, training, selection, fitted thresholds or statistical tests.
    bad = d['bad']
    reports = d['reports'][...,0,:,:,:]
    clean = np.where((bad==0)[...,None,None],reports[...,1,:,:],reports[...,0,:,:])
    switched = np.where((bad==1)[...,None,None],reports[...,1,:,:],reports[...,0,:,:])
    x = inputs(clean,d['width'][...,0,:],d['context'][...,0,:])
    y = inputs(switched,d['width'][...,0,:],d['context'][...,0,:])
    q = weighted(d['truth']).sum(-1)+FEE
    direct = d['action'][...,0]
    selected = d['source'][...,0]
    clean_action = np.nanargmax(predict(x,weights,1).sum(-1)-FEE,axis=-1)
    bad_action = np.nanargmax(predict(y,weights,1).sum(-1)-FEE,axis=-1)
    np.testing.assert_array_equal(np.where(selected==bad,bad_action,clean_action),direct)
    def summary(action):
        gap = np.take_along_axis(q,action[...,None],axis=-1)[...,0]-np.nanmin(q,axis=-1)
        return dict(actions=np.bincount(action.ravel(),minlength=4).tolist(),mean_gap=float(gap.mean()),
                    gap_by_step=gap.mean((0,1)).tolist())
    per_seed = []
    for j in range(3):
        prefix = f'0_{j}_'
        h = d['history'][...,0,:,:]
        z = np.clip((h-weights[prefix+'center'])/weights[prefix+'scale'],-6,6)
        phi = np.concatenate((np.ones_like(z[...,:1]),z,np.tanh(z@weights[prefix+'hidden'])),axis=-1)
        sid = (phi@weights[prefix+'head']).argmin(-1)
        per_seed.append(dict(seed=242001+j,clean=float((sid!=bad).mean())))
    actual_gap = np.take_along_axis(q,direct[...,None],axis=-1)[...,0]-np.nanmin(q,axis=-1)
    mismatch = selected==bad
    return dict(full=summary(direct),clean=summary(clean_action),corrupt=summary(bad_action),
                corrupt_share_of_gap=float(actual_gap[mismatch].sum()/actual_gap.sum()),
                t0_t3_share_of_gap=float(actual_gap[:,:,[0,3]].sum()/actual_gap.sum()),
                actions_when_corrupt=np.bincount(direct[mismatch],minlength=4).tolist(),
                F=summary(np.ones_like(direct)),K=summary(np.zeros_like(direct)),
                clean_rate=float((selected!=bad).mean()),seed_readout=per_seed)


def main(p,out):
    summary = {}
    out.mkdir(exist_ok=True,parents=True)
    with (out/'choices.csv').open('w',newline='') as f,(out/'challenge.csv').open('w',newline='') as g:
        table,forced = [csv.writer(handle,lineterminator='\n') for handle in (f,g)]
        table.writerow(['panel','series','line','world','t','future_steps','n','snapshot_n','snapshot_t',
                        'bad','selected','forecast_0','forecast_1','error_0','error_1',
                        'full','mean_here','short_here','best_now','best_follow','regret','regret_mean']+
                        [key+x for key in ('J_','follow_') for x in LABELS]+
                        [key+x for key in ('score_','mean_score_') for x in LABELS[1:]]+
                        ['MAC_F','MAC_G','MAC_discarded'])
        forced.writerow(['panel','series','line','world','G_minus_F_t2','damage']+
                         ['J_t3_'+x for x in LABELS]+['challenge','blocked','first_P','sustained',
                         'benefit_t3','benefit_t4','benefit_t5','benefit_t6','benefit_t7','benefit_mean'])
        for name,base in [('test',243101),('confirm',243201)]:
            data = panel(p,base)
            summary[name] = describe(data,table,forced,name)
            summary[name]['same_parent'] = counterfactual(data,read(p/'models.npz'))
    (out/'paths.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
