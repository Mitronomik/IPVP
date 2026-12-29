"""Post hoc one-decision interventions. No new learning or follow-on decisions."""
import sys
from pathlib import Path
import numpy as np
from scipy.special import expit
from run39 import ROOT,COHORT,read,N
import score39

def main():
    rows=[]
    for row in COHORT:
        seed=int(row['seed'])
        g=int(row['g'])
        group='pilot' if row['group']=='pilot' else row['origin']
        _,a=read(ROOT/f'artifacts/clock_{seed}.zip')
        _,d=read(ROOT/f'artifacts/habit_{seed}.zip')
        w,b,v,c=[a[k][0] for k in ('w','b','v','c')]
        old=d['act'][0,:,19]
        for j,label in enumerate(['stable','shift','gone']):
            t=d['act'][j,:,8:28]+np.arange(8,28)*g
            y=d['outcome'][j,:,8:28].astype(int)
            assert t.shape==(N,20)
            ix=28*g+np.arange(g)[:,None]-t[:,None,:]-1+21*g*y[:,None,:]
            embedding=w[ix]
            recent=np.broadcast_to(np.arange(20)>=12,y.shape)
            for cond,keep in [('full',np.ones_like(recent)),('recent8',recent),
                              ('hide_old_positive',recent|(y==0)),('hide_old_negative',recent|(y==1))]:
                pred=expit(np.tanh((embedding*keep[:,None,:,None]).sum(2)+b)@v+c)
                pos=pred.argmax(1)
                if cond=='full':
                    assert np.array_equal(pos,d['act'][j,:,28])
                rows.append(dict(group=group,seed=seed,world=label,condition=cond,
                     retain=(pos==old).mean(),hit=(pos==d['loc'][j,:,28]).mean(),
                     predicted_old=pred[np.arange(N),old].mean(),
                     changed=(pos!=d['act'][j,:,28]).mean()))
    score39.write('memory',rows)
if __name__=='__main__':
    if len(sys.argv)>1:
        score39.OUT=Path(sys.argv[1])
    main()
