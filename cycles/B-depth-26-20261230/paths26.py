"""Descriptive decomposition after the registered B-depth-26 analyses."""
import csv
import json
from pathlib import Path
import sys
import numpy as np
from audit26 import panel,weighted,MODES,WORLDS,request_features,read

ACTIONS = 'KFGP'
ROUTES = 'FKRVC'
FEE = .00025*(np.arange(4)>0)


def write(writer,row):
    writer.writerow(['' if isinstance(v,float) and not np.isfinite(v) else v for v in row])


def describe(d,w,table,paired,name):
    a = d['action'][...,0]
    plan = d['plan'][...,0]
    ask = plan==4
    q = weighted(d['truth']).sum(-1)+FEE
    best = np.nanargmin(q,axis=-1)
    take = lambda x,idx: np.take_along_axis(x,idx[...,None],axis=-1)[...,0]
    prev = d['options'][...,0]
    available = d['valid'][...,0,2]
    selected = np.where(available,d['direct'],prev)
    assert np.array_equal(a,np.where(ask,selected,prev))
    true,base,pair = [take(q,idx) for idx in (a,prev,selected)]
    regret = true-np.nanmin(q,axis=-1)
    gain = base-true
    offers = d['votes'][...,0,:]
    silent = available&(offers!=2).all(-1)
    omitted = available&(d['options'][...,1:]!=2).all(-1)
    first_G = np.broadcast_to(d['flips'][:,None,:,1]>0,a.shape)
    duel = d['cf_duel']
    f = np.where(first_G[...,None],duel[...,1,:],duel[...,0,:])
    g = np.where(first_G[...,None],duel[...,0,:],duel[...,1,:])
    immediate = weighted(g)<weighted(f)
    veto = immediate&(g[...,1]-f[...,1]>.002)
    assert np.array_equal((selected==2)&available,immediate&~veto)
    def stats(mask):
        opt = mask&(best==2)
        return dict(n=int(mask.sum()),lines=int(mask.any((1,2)).sum()),
                    available=int(available[mask].sum()),asked=int(ask[mask].sum()),
                    optimal=int(opt.sum()),requested_when_optimal=int(ask[opt].sum()),
                    offered_after_C=int((selected[opt]==2).sum()),
                    missed_no_C=int((opt&~ask&(a!=2)).sum()),
                    missed_veto=int((opt&ask&veto).sum()),
                    missed_current=int((opt&ask&~immediate).sum()),
                    changed=int((prev[mask]!=a[mask]).sum()),
                    veto=int((ask&veto&mask).sum()),veto_prevented_harm=int((ask&veto&mask&(q[...,2]>q[...,1])).sum()),
                    G=int((a[mask]==2).sum()),G_after_C=int((ask[mask]&(a[mask]==2)).sum()),
                    hits=int((a[opt]==2).sum()),hits_after_C=int((ask[opt]&(a[opt]==2)).sum()),
                    harmful=int(((a==2)&(true>q[...,1])&mask).sum()),
                    savings=float(gain[mask].sum()),regret=float(regret[mask].sum()))
    results = dict(all=stats(np.ones_like(a,bool)),silent=stats(silent),omitted=stats(omitted),
                   first_G=stats(available&first_G),first_F=stats(available&~first_G))
    results['by_world'] = {world:stats(np.broadcast_to((np.arange(4)==b)[:,None],a.shape))
                           for b,world in enumerate(WORLDS)}
    results['by_step'] = [stats(np.broadcast_to(np.arange(6)==t,a.shape)) for t in range(6)]
    minimum = np.nanmin(q,axis=-1)
    reachable = np.minimum(pair,base)
    both = np.where(available,np.minimum(q[...,1],q[...,2]),base)
    results['ceiling'] = dict(old=float((base-minimum).mean()),full=float((true-minimum).mean()),
                              choose_path=float((reachable-minimum).mean()),
                              choose_copy=float((np.minimum(both,base)-minimum).mean()),
                              gate_excess=float((true-reachable).mean()),
                              possible_improvement=float((base-reachable).mean()))
    results['individual'] = []
    x = request_features(d,w)[...,0,:]
    for j in range(3):
        prefix = f'gate_{j}_'
        z = np.clip((x-w[prefix+'center'])/w[prefix+'scale'],-6,6)
        phi = np.concatenate((np.ones_like(z[...,:1]),z,np.tanh(z@w[prefix+'hidden'])),axis=-1)
        p = (phi@w[prefix+'head']>0)&available
        u = np.where(p,selected,prev)
        results['individual'].append(dict(seed=263501+j,requests=int(p.sum()),
            action_G=int((u==2).sum()),regret=float((take(q,u)-minimum).mean())))
    cost = weighted(d['test_loss'])+.00025*np.pad(d['action']>0,((0,0),(0,0),(0,2),(0,0)),
                                                constant_values=True)
    for i,b in np.ndindex(a.shape[:2]):
        scenario = ''.join('AB'[v] for v in (d['law'][i,b]^d['law'][i,b,0]))
        paired.writerow([name,*d['seeds'][i],WORLDS[b],scenario,d['direction'][i],
                         ''.join(ROUTES[z] for z in plan[i,b]),''.join(ACTIONS[z] for z in a[i,b]),
                         *cost[i,b].mean(0)])
        for t in range(6):
            k = i,b,t
            key = i,b,t,0
            extra = d['probes'][key]
            write(table,[name,*d['seeds'][i],WORLDS[b],t,d['width'][key][0],d['width'][key][3],
                         int(d['flips'][i,t,0]),ACTIONS[offers[k][0]],ACTIONS[offers[k][1]],
                         int(silent[k]),int(omitted[k]),ACTIONS[d['options'][k][1]],ACTIONS[d['options'][k][2]],
                         d['pred'][key],ROUTES[plan[k]],int(first_G[k]) if available[k] else '',
                         *f[k],*g[k],int(veto[k]),ACTIONS[selected[k]] if available[k] else '',
                         ACTIONS[a[k]],ACTIONS[prev[k]],ACTIONS[best[k]],*q[k],regret[k],gain[k],
                         extra,(extra-40)//2 if ask[k] else 0,*d['mac'][key]])
    return results


def main(p,out):
    summary = {}
    out.mkdir(exist_ok=True,parents=True)
    with (out/'choices.csv').open('w',newline='') as f,(out/'paired.csv').open('w',newline='') as g:
        table,paired = [csv.writer(handle,lineterminator='\n') for handle in (f,g)]
        table.writerow(['panel','series','line','regime','t','width','snapshot_n','advisor_flip',
                        'slot_0_vote','slot_1_vote','silent','omitted','V_here','R_here','score_C',
                        'route','G_first','cf_F_current','cf_F_old','cf_G_current','cf_G_old','cf_veto',
                        'C_here','action','old_here','best','Q_K','Q_F','Q_G','Q_P','regret','saving',
                        'probes','C_probes','mac_F','mac_G'])
        paired.writerow(['panel','series','line','regime','physics','direction','routes','actions']+
                        ['J_'+k for k in MODES])
        for name,base in [('test',263101),('confirm',263201)]:
            summary[name] = describe(panel(p,base),read(p/'models.npz'),table,paired,name)
    (out/'paths.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
