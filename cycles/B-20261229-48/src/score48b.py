"""Apply the registered B48A gates to both retrained variants."""
import pandas as pd
from scipy.stats import t
from run48a import ROOT,PANEL,SETTINGS,policies,previous,read,restore,np,N
from run48b import ARMS
from reference48 import payoff,optimum
from score48a import exact

out = ROOT/'results'
results,tests,pairs = [],[],[]
for row in PANEL:
    seed = int(row['seed'])
    _,d = read(ROOT/f'artifacts/coverage_{seed}.zip')
    g = payoff(previous(seed)[0])
    opt = optimum(g)[0]
    both = {}
    for arm in ARMS:
        net = restore({k[len(arm)+1:]:v for k,v in d.items() if k.startswith(arm+'_')})
        cache,group = {},{}
        for j,(kind,prior) in enumerate(SETTINGS):
            pi = policies(net,kind,prior,cache)
            v,n = exact(pi,kind,g)
            a = d[arm+'_trace'][j]%2
            q = a[N]
            used = np.flatnonzero(q)
            first = int(used[0]+1) if len(used) else -1
            timely = np.mean([path[cut-1:cut+11].sum()>=2
                              for path,cut in zip(a[N+1:],d['cuts'])])
            rec = dict(seed=seed,arm=arm,kind=kind,prior=prior,first=first,quiet=q.sum(),
                       net=v,count=n,timely=timely,fraction=v/opt,
                       observed=(a[:N]*d['cash'].astype(float)).sum(1).mean())
            group[kind,prior] = rec
            results.append(rec)
        x = group['update',.5]
        gate = dict(wait=2<=x['first']<=16,avoid=group['blind',.5]['quiet']<=1,
                    efficient=x['fraction']>=.8,beats_fixed=x['net']>group['fixed',.5]['net'],
                    timely=x['timely']>=.8)
        tests.append(dict(seed=seed,arm=arm,**gate,passed=all(gate.values())))
        both[arm] = group
    a,b = [both[k]['update',.5] for k in ARMS]
    pairs.append(dict(seed=seed,delta=b['net']-a['net'],win=b['net']>a['net'],
                      observed=b['observed']-a['observed'],
                      retained=both['coverage']['known',.5]['fraction']>=.90))
df,gt,paired = map(pd.DataFrame,(results,tests,pairs))
df.to_csv(out/'coverage.csv',index=False,float_format='%.12g')
gt.to_csv(out/'criteriaB.csv',index=False)
paired.to_csv(out/'pairedB.csv',index=False,float_format='%.12g')
print(gt.drop(columns='seed').groupby('arm').sum().T)
print('wins',paired.win.sum(),'retained',paired.retained.sum())
print(df.query("kind=='update' or kind=='known'").drop(columns=['seed','first']).groupby(
    ['arm','kind','prior']).mean().round(7).to_string())
print('mean and paired 95% limits')
for k in ['delta','observed']:
    mu,r=paired[k].mean(),t.ppf(.975,12)*paired[k].sem()
    print(k,mu,mu-r,mu+r)
