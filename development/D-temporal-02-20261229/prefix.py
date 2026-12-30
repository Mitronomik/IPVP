"""Descriptive prefix intervention. Uses fitted weights and recorded histories only."""
import csv
from pathlib import Path
import time2 as m
import numpy as np


@m.torch.no_grad()
def step(model,p,actions,bits):
    l,r,x=m.candidates(p,actions,bits)
    u=model(m.torch.from_numpy(x)).numpy()
    return np.where(u[:,1]>u[:,0],r,l),r


def main():
    m.torch.set_num_threads(1)
    folder=Path(__file__).parent/'results'
    rows=[]
    for seed in m.SEEDS:
        with np.load(folder/f'fit_{seed}.npz') as raw:
            model=m.restore(raw)
        for p in m.PERIODS:
            with np.load(folder/f'events_{seed}_{p}.npz') as z:
                s=z['onset'].astype(int)
                truth=z['truth']
                trace=z['trace'][0]
            for j,name in enumerate(m.WORLDS[:2]):
                comparisons=[]
                for t in range(6,16):
                    ix=(s<=t)&(t<s+6)
                    a=(trace[j,ix,:t]%8).astype(int)
                    b=(trace[j,ix,:t]//8).astype(bool)
                    target=truth[j,ix,t]
                    actual,r=step(model,p,a,b)
                    np.testing.assert_array_equal(actual,trace[j,ix,t]%8)
                    cut,_=step(model,p,a[:,-3:],b[:,-3:])
                    np.testing.assert_array_equal(cut,r)
                    altered=a.copy()
                    altered[:,:-3]=(altered[:,:-3]+1)%p
                    shift,rr=step(model,p,altered,b)
                    np.testing.assert_array_equal(rr,r)
                    comparisons.append(np.column_stack((actual!=cut,actual!=shift,actual==target,
                                                       cut==target,shift==target)))
                results=np.concatenate(comparisons)
                assert len(results)==512*6
                rows.append(dict(seed=seed,p=p,world=name,n=len(results),
                                 **dict(zip(('changed_cut','changed_rotate','hit','hit_cut','hit_rotate'),
                                            results.mean(0).tolist()))))
    path=folder.parent/'prefix.csv'
    m.table(path,rows,path.exists())
    for name in m.WORLDS[:2]:
        print(name,{k:round(float(np.mean([r[k] for r in rows if r['world']==name and r['p']!=7])),6)
                    for k in ('changed_cut','changed_rotate','hit','hit_cut','hit_rotate')})


if __name__=='__main__':
    main()
