"""Check the budget match and cycle actions against paid-visit indices, from stored files only."""
from pathlib import Path
import numpy as np
import csv

def data(name):
    with np.load(Path('raw')/(name+'.npz')) as file:
        return dict(file)
raw=data('paid_cycle')['actions']
with open('results/policy_means.csv') as table:
    means={(r['panel'],r['method']):r for r in csv.DictReader(table)}
for i,key in enumerate(['Main','Echo','Twice','Noise']):
    counts=np.zeros((6,3),int)
    for k in range(12):
        t=data('tape%d'%(2001+k));sel=data(key+str(2001+k))['selected'][0]%4
        old=1 if key=='Twice' else 0
        tau=t['late' if old else 'tau']
        at=np.arange(64)[:,None,None]
        direct=np.where(at>=tau,np.array([1,0,2] if old else [0,1,2])[:,None],old*(at>=t['early']))
        actual=t['p']^t['z']
        import itertools
        for perm,map_ in enumerate(itertools.permutations([0,1,2])):
            live=np.array(map_)[direct]
            for j in range(6):
                act=raw[k,i,j,:,perm]
                assert np.array_equal(act<3,np.broadcast_to(t['p'][:,None]>0,act.shape) if j==0 else sel[j-1,:,perm]<3)
                neg=(t['bit'][:,None]<0)&(actual[:,None]==0)
                bad=np.zeros_like(act,dtype=bool)
                for log,num in enumerate(map_):
                    alt=t['p']^t['fake'][:,:,log]
                    if log==0 and key=='Echo':alt=t['p']
                    good=actual^t['noise'] if key=='Noise' else actual
                    report=np.where(live==num,good[:,None],alt[:,None])
                    bad|=(act==num)&neg&(report>0)
                planned=(np.cumsum(bad,axis=0)-bad)%3
                assert np.array_equal(act,np.where(act<3,planned,3))
                ix=np.s_[-16:,1:]
                counts[j]+=[(act[ix]<3).sum(),(act[ix]==live[ix]).sum(),0 if j==0 else (sel[j-1,:,perm][ix]==live[ix]).sum()]
    b,c,n=counts[1:].sum(0)
    for meth,val in [('native',n),('paid_cycle',c)]:
        row=means[key,meth]
        assert abs(float(row['live_count'])*60-val)<1e-7 and abs(float(row['buy_count'])*60-b)<1e-7
    print(key,'purchases',b,'D35',n,'matched cycle',c,'by seed',counts[1:].tolist())
