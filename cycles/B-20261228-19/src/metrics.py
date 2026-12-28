"""Prespecified endpoints per run. All MSEs address the latent law, not sampled bits."""
import csv, sys
from pathlib import Path
import numpy as np
from scipy.stats import t
from experiment import ROOT, POOL, RULES, CONDS, CONTROL, path, read

def scores(a):
    sign = np.array([-1,1])
    moves = a['side']*sign<0
    stays = a['side']*sign>0
    success = stays[:,2]&moves[:,4]
    mse = a['mse'].mean(-1)
    loss = a['losses'][...,48:].mean((2,3))/4
    old = a['old_mass'].astype(float)[:,11].mean((1,2))
    swap = ((a['swapped']-a['truth'][[0,4],:,None,:])**2).mean((1,2,3))
    paired = success[0,11].mean()
    penalty = swap.mean()-mse[0,[0,4]].mean()
    stable = mse[5,0]-mse[0,0]
    step = 1-mse[0,4]/mse[1,4]
    checks = [paired>=.8, old[4]<=.1, old[0]>=.3, step>=.25, stable>0, penalty>0]
    cost = loss[0,1]-loss[0,0]
    benefit = loss[1,0]-loss[1,1]
    result = dict(pair12=paired, mass_step=old[4],mass_stable=old[0],mass_two=old[2],
                  gain_step=step, gain_stable=stable, exchange_loss=penalty,
                  exchanged_stable=swap[0],exchanged_step=swap[1],
                  **dict(zip(['pair_ok','drop_ok','keep_ok','step_ok','stable_ok','swap_ok'],map(int,checks))),
                  passed=int(all(checks)), cost=cost, benefit=benefit,
                  cost_ok=int(cost<=.005), benefit_ok=int(benefit>=.01),
                  transfer=int(cost<=.005 and benefit>=.01))
    return result, moves, stays, success, mse, loss

def csvout(file, rows):
    with open(file,'w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

def ci(x):
    x = np.asarray(x)
    w = t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))
    return dict(mean=x.mean(),lo=x.mean()-w,hi=x.mean()+w)

def wilson(k,n):
    z = 1.959963984540054
    c = (k+z*z/2)/(n+z*z)
    w = z*np.sqrt(k*(1-k/n)+z*z/4)/(n+z*z)
    return dict(share=k/n,low=max(0.,c-w),high=min(1.,c+w))

def panel(series,root):
    output = root/series
    output.mkdir(parents=True,exist_ok=True)
    by, method, transfer, time, compare = [],[],[],[],[]
    for i,info in enumerate(POOL):
        file = path(i) if series=='19' else ROOT/f"artifacts/rare_{info['seed']}.zip"
        m,a = read(file)
        assert all(m[k]==v for k,v in info.items())
        r,moves,stays,success,mse,loss = scores(a)
        key = dict(panel=info['group']+info['origin'],seed=info['seed'])
        by.append(dict(**key,**r))
        for j,name in enumerate(RULES):
            method.append(dict(**key,method=name,balanced=mse[j,:5].mean(),
                               **dict(zip(CONDS,mse[j])),pair12=success[j,11].mean(),
                               pair4=success[j,3].mean(),pair8=success[j,7].mean(),
                               false_two_peak=moves[j,2].mean((1,2)).max()))
        for j,name in enumerate(CONTROL):
            for k,world in enumerate(['stable','switch']):
                acts=a['actions'][k,j,:,48:]
                rank=np.take_along_axis(np.column_stack([a['rank'],np.full(len(acts),4)]),acts,1)
                counts=np.array([(rank==v).sum(1) for v in range(4)])
                transfer.append(dict(**key,world=world,method=name,error=loss[k,j],
                                     checks=(acts<4).sum(1).mean(),
                                     **{'r'+str(v):counts[v].mean() for v in range(4)},
                                     below12=(counts[[0,3]]<12).mean(),
                                     both12=(counts[[0,3]]>=12).all(0).mean()))
        for k,name in enumerate(CONDS):
            for j in range(32):
                time.append(dict(**key,condition=name,after=j+1,
                                 crossed=moves[0,k,j].mean(),
                                 ever=moves[0,k,:j+1].any(0).mean(),
                                 pair=success[0,j].mean() if name=='step' else '',
                                 old=a['old_mass'][k,j].astype(float).mean(),
                                 gate=a['gate'][k,j].astype(float).mean(),mse=a['mse'][0,k,j],
                                 p_low=a['prediction'][k,j,:,0].astype(float).mean(),
                                 p_high=a['prediction'][k,j,:,1].astype(float).mean()))
    for name,rows in [('scores',by),('controls',method),('transfer',transfer),('time',time)]:
        csvout(output/(name+'.csv'),rows)
    summary, rates, curves, aggregate, budget=[],[],[],[],[]
    for group in ('main16','main16F','pilot16','pilot16F'):
        sel=lambda rows:[r for r in rows if r['panel']==group]
        part=sel(by)
        for k in list(part[0])[2:]:
            x=[r[k] for r in part]
            if k.endswith('_ok') or k in ('passed','transfer'):
                rates.append(dict(panel=group,metric=k,k=sum(x),n=len(x),**wilson(sum(x),len(x))))
            else:
                summary.append(dict(panel=group,metric=k,**ci(x)))
        for j,name in enumerate(RULES):
            part=[r for r in sel(method) if r['method']==name]
            means={k:np.mean([r[k] for r in part]) for k in list(part[0])[3:]}
            aggregate.append(dict(panel=group,method=name,**means))
            if not j:
                ref=np.array([r['balanced'] for r in part])
            else:
                d=np.array([r['balanced'] for r in part])-ref
                compare.append(dict(panel=group,control=name,net_better=int(sum(d>0)),**ci(d)))
        for world in ('stable','switch'):
            for name in CONTROL:
                part=[r for r in sel(transfer) if r['method']==name and r['world']==world]
                budget.append(dict(panel=group,world=world,method=name,
                                   **{k:np.mean([r[k] for r in part]) for k in list(part[0])[4:]}))
        for name in CONDS:
            for j in range(1,33):
                part=[r for r in sel(time) if r['condition']==name and r['after']==j]
                curves.append(dict(panel=group,condition=name,after=j,
                                   **{k:np.mean([r[k] for r in part]) if part[0][k]!='' else ''
                                      for k in list(part[0])[4:]}))
    for name,rows in [('rates',rates),('means',summary),('comparisons',compare),
                      ('methods',aggregate),('budget',budget),('curves',curves)]:
        csvout(output/(name+'.csv'),rows)
    print(series,[(r['metric'],r['k']) for r in rates if r['panel']=='main16'])
    print([(r['metric'],round(r['mean'],5)) for r in summary if r['panel']=='main16'])

if __name__=='__main__':
    panel(sys.argv[1],Path(sys.argv[2]) if len(sys.argv)>2 else ROOT/'results')
