"""Exploratory decomposition on common prefix. Partitions cannot establish causal effects."""
import csv, numpy as np
from collections import defaultdict
groups=defaultdict(list)
for s in (71,83,97):
    for onset in (9,17,25):
        with np.load(f'raw/exam{s}_long{onset}.npz') as u:long=dict(u)
        for L in (6,12):
            with np.load(f'raw/exam{s}_t{onset}_{L}.npz') as u:
                i=onset-1;j=i+L
                hit=u['route_own'][:,i:j,0]
                seen=(hit&u['target'][:,i:j]).any(1)
                assert np.array_equal(hit,long['route_own'][:,i:j,0])
                post=slice(j+4,j+8)
                for k,mask in [('miss',~hit.any(1)),('no_positive',hit.any(1)&~seen),('positive',seen),('all',np.ones(512,bool))]:
                    a=[]
                    for d in [long,u]:
                        for v in [d['prediction'],d['route_own'][:,:,0]]:
                            a.append(v[mask,post].mean(1))
                    groups[L,k].append(np.column_stack(a))
with open('results/prefix.csv','x') as out:
    w=csv.writer(out)
    w.writerow(['duration','prefix','n','share','forecast_long','checks_long','forecast_short','checks_short','contribution_forecast','contribution_checks'])
    for (L,k),data in groups.items():
        v=np.vstack(data)
        avg=v.mean(0) if len(v) else np.zeros(4)
        fraction=len(v)/4608
        row=[L,k,len(v),fraction,*avg,*((avg[:2]-avg[2:])*fraction)]
        print(L,k,len(v),np.round(row[3:],5))
        w.writerow(row)
