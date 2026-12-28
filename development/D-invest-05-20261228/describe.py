"""Exploratory breakdown after seeing the outcome. Same observations, no new trials."""
import numpy as np
import csv
rows=[]
for s in (11,23,37):
    for k in (1,2,3,4):
        v=np.genfromtxt(f'results/pairs{s}_{k}.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
        core=v['core']==1
        for sign,m in [('+',core&(v['gap']>0)),('-',core&(v['gap']<0)),('0',core&(v['gap']==0))]:
            if not np.any(m):continue
            row=dict(seed=s,offer=k,sign=sign,n=m.sum(),queries=v['request'][m].sum(),
                     bayes_queries=(v['bayes_choice'][m]>=3).sum())
            for key in ('keep0','switch1','defer','own_cost','optimal','sham_score','own_score'):
                row[key]=v[key][m].mean()
            rows.append(row)
with open('results/by_sign.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
data=list(csv.DictReader(open('results/summary.csv')))
for k in [(1,2),(1,),(2,),(3,),(4,)]:
    group=[r for r in data if r['group']=='core' and int(r['offer']) in k]
    print(k,{col:round(float(np.mean([float(r[col]) for r in group])),8) for col in
        ('precise_cross','request','keep0','switch1','defer','own_score','sham_score','drop','replay_score','own_cost','sham_cost','replay_cost','random_cost','nocheck','optimal','keep_cost','switch_cost')})
