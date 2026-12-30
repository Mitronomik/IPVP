"""Descriptive B-depth-25 breakdown after the registered tests. No refitting."""
import csv
import json
from pathlib import Path
import sys
import numpy as np
from audit25 import panel,weighted,MODES,WORLDS,before_check,read

ACTIONS = 'KFGP'
ROUTES = 'FKRV'
FEE = .00025*(np.arange(4)>0)


def write(writer,row):
    writer.writerow(['' if isinstance(v,float) and not np.isfinite(v) else v for v in row])


def describe(d,w,table,paired,name):
    a = d['action'][...,0]
    plan = d['plan'][...,0]
    chosen = d['source'][...,0]
    wrong = d['bad']==chosen
    first = wrong & (wrong.cumsum(-1)==1)
    after = np.pad(first[:,:,:-1],((0,0),(0,0),(1,0)))
    q = weighted(d['truth']).sum(-1)+FEE
    best = np.nanargmin(q,axis=-1)
    pred = d['pred'][...,0,:]
    options = np.concatenate([np.ones((*a.shape,1),int),d['options'][...,::-1]],axis=-1)
    scores = np.concatenate([np.zeros((*a.shape,1)),pred[...,::-1]],axis=-1)
    assert np.array_equal(plan,scores.argmax(-1))
    take = lambda x,idx: np.take_along_axis(x,idx[...,None],axis=-1)[...,0]
    no = take(options,scores[...,:3].argmax(-1))
    assert np.array_equal(a,take(options,plan))
    regret = take(q,a)-np.nanmin(q,axis=-1)
    saving = take(q,no)-take(q,a)
    true = take(q,a)
    missed = (best==2)&(a!=2)
    harm = (a>=2)&(true>q[...,1])
    delay = (a==0)&(true>q[...,1])
    def stats(mask):
        selected = mask&(chosen>=0)
        return dict(n=int(mask.sum()),lines=int(mask.any((1,2)).sum()),
                    actions=np.bincount(a[mask],minlength=4).tolist(),
                    routes=np.bincount(plan[mask],minlength=4).tolist(),
                    one_source=int(selected.sum()),wrong=int(wrong[mask].sum()),
                    verified_wrong=int((wrong[mask]&(plan[mask]==3)).sum()),
                    changed=int((no[mask]!=a[mask]).sum()),
                    savings=float(saving[mask].sum()),missed=int(missed[mask].sum()),
                    harm=int(harm[mask].sum()),delay=int(delay[mask].sum()),
                    cost=float(regret[mask].sum()))
    results = dict(first_bad=stats(first),next_choice=stats(after),
                   has_next=int(after.sum()),correct_after=int((after&(chosen>=0)&~wrong).sum()),
                   all=stats(np.ones_like(first)),G_optimal=int((best==2).sum()),
                   G_hits=int(((best==2)&(a==2)).sum()),
                   lost_G_share=float(regret[missed].sum()/regret.sum()),
                   V_vs_without=dict(better=int((saving>0).sum()),worse=int((saving<0).sum())),
                   V_match=stats((plan==3)&(chosen!=d['bad'])),V_mismatch=stats((plan==3)&wrong))
    # Separate response limitations from gate limitations. These comparisons
    # use withheld Q values and cannot be deployed.
    offers_growth = (options==2).any(-1)
    possible = take(q,options[...,0])
    for m in (1,2,3):
        possible = np.minimum(possible,take(q,options[...,m]))
    results['menu'] = dict(G_optimal_and_offered=int(((best==2)&offers_growth).sum()),
        G_optimal_V=int(((best==2)&(options[...,3]==2)).sum()),
        G_optimal_R=int(((best==2)&(options[...,2]==2)).sum()),
        G_missed_and_offered=int((offers_growth&missed).sum()),
        G_missed_unavailable=int((~offers_growth&missed).sum()),
        menu_floor=float((possible-np.nanmin(q,axis=-1)).mean()),
        gate_excess=float((true-possible).mean()))
    results['by_world'] = {world:stats(np.broadcast_to((np.arange(4)==b)[:,None],a.shape))
                           for b,world in enumerate(WORLDS)}
    results['by_step'] = [stats(np.broadcast_to(np.arange(6)==t,a.shape)) for t in range(6)]
    results['individual'] = []
    x = before_check(d)[...,0,:]
    for j in range(3):
        prefix = f'gate_{j}_'
        z = np.clip((x-w[prefix+'center'])/w[prefix+'scale'],-6,6)
        phi = np.concatenate((np.ones_like(z[...,:1]),z,np.tanh(z@w[prefix+'hidden'])),axis=-1)
        rank = phi@w[prefix+'head']
        p = np.concatenate([np.zeros_like(rank[...,:1]),rank[...,::-1]],axis=-1).argmax(-1)
        u = take(options,p)
        results['individual'].append(dict(seed=253501+j,verifications=int((p==3).sum()),
            action_F=int((u==1).sum()),regret=float((take(q,u)-np.nanmin(q,axis=-1)).mean())))
    cost = weighted(d['test_loss'])+.00025*np.pad(d['action']>0,((0,0),(0,0),(0,2),(0,0)),
                                                constant_values=True)
    for i,b in np.ndindex(a.shape[:2]):
        scenario = ''.join('AB'[v] for v in (d['law'][i,b]^d['law'][i,b,0]))
        pos = np.flatnonzero(first[i,b])
        paired.writerow([name,*d['seeds'][i],WORLDS[b],scenario,d['direction'][i],pos[0] if len(pos) else '',
                         ''.join(ROUTES[z] for z in plan[i,b]),''.join(ACTIONS[z] for z in a[i,b]),
                         *cost[i,b].mean(0)])
        for t in range(6):
            k = i,b,t
            key = i,b,t,0
            reports = weighted(d['first'][key][:,0])
            direct = chosen[k]<0
            write(table,[name,*d['seeds'][i],WORLDS[b],t,d['width'][key][0],d['width'][key][3],
                         d['bad'][k],'' if direct else chosen[k],int(first[k]),int(after[k]),
                         *reports,weighted(d['check'][key]),*pred[k],ROUTES[plan[k]],
                         ACTIONS[a[k]],ACTIONS[no[k]],ACTIONS[best[k]],*q[k],regret[k],saving[k],
                         int(missed[k]),int(harm[k]),int(delay[k]),d['probes'][key],*d['mac'][key]])
    return results


def main(p,out):
    summary = {}
    out.mkdir(exist_ok=True,parents=True)
    with (out/'choices.csv').open('w',newline='') as f,(out/'paired.csv').open('w',newline='') as g:
        table,paired = [csv.writer(handle,lineterminator='\n') for handle in (f,g)]
        table.writerow(['panel','series','line','regime','t','width','snapshot_n','bad','source',
                        'first_bad','after_bad','report_0_K','report_1_K','observed_K','score_V',
                        'score_R','score_K','route','action','without_here','best','Q_K','Q_F','Q_G',
                        'Q_P','regret','saving','missed_G','harm','delay','probes','mac_F','mac_G'])
        paired.writerow(['panel','series','line','regime','physics','direction','first_bad_t',
                         'routes','actions']+['J_'+k for k in MODES])
        for name,base in [('test',253101),('confirm',253201)]:
            summary[name] = describe(panel(p,base),read(p/'models.npz'),table,paired,name)
    (out/'paths.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
