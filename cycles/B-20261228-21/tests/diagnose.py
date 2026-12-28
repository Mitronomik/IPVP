"""Reproduce the original pilot tie without reading or scoring any outcomes."""
import sys
sys.path.insert(0,'src')
from study import *
a=train(POOL[2]['seed'])
for g in GROUP:
    d=panel(POOL[2]['seed'],g)
    p=effects(sub(a,'effect'),d['tape'][...,:-1,:])
    q=sub(a,'choice')
    v=values(q,p)
    change=np.roll(values(q,np.roll(p,1,1)),-1,1)
    assert np.abs(v-change).max()<1.e-12
    first=argbest(v,d['lottery'])
    second=argbest(change,d['lottery'])
    for j in np.flatnonzero(first!=second):
        print('Group',g,'case',j,'original/reordered',first[j],second[j])
        for k in (first[j],second[j]):
            print(k,repr(float(v[j,k])),repr(float(change[j,k])))
        print('Input max absolute difference',np.max(abs(np.sort(p[j,first[j]])-np.sort(p[j,second[j]]))))
