"""Descriptive cross-checks after opening outcomes."""
from pathlib import Path
import pandas as pd
import numpy as np
from run59 import ROOT,read,agent

A = ROOT/'A'
t = pd.read_csv(A/'results/cases.csv.gz')
ordered = t[t.label.isin(['first','last'])]
items = []
for (seed,k),part in ordered.groupby(['seed','index']):
    if part.label.nunique()!=2:
        continue
    rec = dict(seed=seed,index=k,m=part.m.iloc[0])
    for tag in ('learned','zero_learned'):
        probs = []
        for label in ('first','last'):
            block = part[part.label==label]
            rec[label+'_n'] = len(block)
            rec[tag+'_'+label] = int(block[tag+'_hit'].sum())
            probs.append(block[tag+'_hit'].mean())
        rec[tag+'_both'] = np.prod(probs)
    items.append(rec)
pairs = pd.DataFrame(items)
pairs.to_csv(A/'results/switches.csv',index=False)
print('Same weights, opposite orders',len(pairs),'across',pairs.seed.nunique(),'lines')
for tag in ('learned','zero_learned'):
    p = pairs[tag+'_both']
    print(tag,'any correct in both',sum(p>0),'all correct in both',sum(p==1),'mean paired',p.mean())

# Supply the exact candidate lengths and positions for every order-dependent trial.
items = []
for seed,part in ordered.groupby('seed'):
    _,d = read(A/f'artifacts/fresh_{seed}.zip')
    idx = {(k,r):i for i,(k,r) in enumerate(zip(d['index'],d['rep']))}
    for _,row in part.iterrows():
        i = idx[row['index'],row.rep]
        for j,tag in enumerate(agent.NAMES[:7]):
            m,pos = d['requests'][i,j]
            items.append(dict(seed=seed,index=row['index'],rep=row.rep,target=row.m,
                              order=row.label,lag=row.lag,coarse=row.coarse,plan=tag,
                              m=m,j=pos,code=row[tag],selected=int(row.learned==j),
                              original=int(row.zero_learned==j)))
plans = pd.DataFrame(items)
plans.to_csv(A/'results/order_trials.csv',index=False)
print(plans.query('seed==39100000 and index==6636').to_string(index=False))
rows = []
for name,folder in [('59',ROOT),('59A',A)]:
    frame = pd.read_csv(folder/'results/cases.csv.gz')
    for group,sub in frame.groupby('group'):
        for label,mask in [('all',sub.m>=-1),('solo',sub.label=='solo'),('clean',sub.label=='clean'),
                ('ordered',sub.label.isin(['first','last'])),('pair',sub.label.isin(['first','last','both'])),
                ('strict_ordered',sub.label.isin(['first','last'])&(sub.runner==0)),
                ('blocked',sub.label=='blocked'),('known',sub.known==1)]:
            x = sub[mask]
            if x.empty:
                continue
            for tag in ['learned','single','greedy','reverse','only_first','only_last']+(['zero_learned'] if name=='59A' else []):
                actions = x[tag]
                rows.append(dict(series=name,group=group,subset=label,arm=tag,n=len(x),
                     pairs=actions.between(3,6).sum(),calls=(actions<7).sum(),hits=x[tag+'_hit'].sum(),
                     runner=x.runner.sum(),expense=round(agent.PRICE[actions].sum(),2)))
counts = pd.DataFrame(rows)
counts.to_csv(ROOT/'results/counts.csv',index=False)
print(counts.query("group=='fresh' and arm=='learned'").to_string(index=False))
