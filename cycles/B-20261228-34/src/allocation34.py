"""B34C. Exact expected performance over matched reassignments of observed budgets."""
from pathlib import Path
import numpy as np
import sys
from family34 import ROWS,ROOT,read,summarize,write

def score(dest):
    meta,d=read(ROOT/'artifacts/stop.zip')
    levels=np.array(meta['levels'])
    rows=[]
    details=[]
    for i,r in enumerate(ROWS):
        ix=np.arange(i*24,i*24+24)
        stage,take=d['decisions'][0][:,ix]
        fixed=d['decisions'][3:,1,:][:,ix].T
        labels=np.tile(np.array(['X','weakL','weakP']),8)
        np.testing.assert_array_equal(fixed[np.arange(24),stage],take)
        one=np.eye(4)[stage]
        per_mode=np.zeros_like(one)
        for k in ('X','weakL','weakP'):
            per_mode[labels==k]=one[labels==k].mean(axis=0)
        mean=levels[stage].mean()
        high=max(1,int(np.searchsorted(levels,mean)))
        frac=(mean-levels[high-1])/(levels[high]-levels[high-1])
        a=np.zeros_like(one)
        a[:,high-1]=1-frac
        a[:,high]=frac
        weights=dict(learned=one,random=np.broadcast_to(one.mean(0),one.shape),
                     within=per_mode,adjacent=a)
        prob=np.take_along_axis(d['expected'][ix],fixed[:,:,None],axis=-1)[:,:,0]
        net=prob-.5-.02*(fixed!=0)-np.array(meta['cost'])
        row=dict(r)
        for k,wt in weights.items():
            np.testing.assert_allclose(wt.sum(1),1.)
            np.testing.assert_allclose(np.mean(wt@levels),mean)
            hit=(wt*((prob-.5)>.02)).sum(1)
            use=(wt*(fixed!=0)).sum(1)
            payoff=(wt*net).sum(1)
            row.update({k+'_active':(wt@levels).mean(),k+'_net':payoff.mean(),
                        k+'_noise':use[labels=='X'].mean(),k+'_success':hit[labels!='X'].mean(),
                        k+'_L':hit[labels=='weakL'].mean(),k+'_P':hit[labels=='weakP'].mean()})
            if k!='learned':
                for metric in ('net','success','noise'):
                    row['over_'+k+'_'+metric]=row['learned_'+metric]-row[k+'_'+metric]
            for t in range(24):
                details.append(dict(**r,mode=labels[t],rep=t//3,rule=k,
                    **{'p'+str(n):wt[t,j] for j,n in enumerate(levels)},
                    active=wt[t]@levels,net=payoff[t],hit=hit[t],take=use[t]))
        rows.append(row)
    summarize(rows,dest,'allocation_')
    write(dest/'allocation_episodes.csv',details)

if __name__=='__main__': score(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
