"""Descriptive timing sensitivity, after primary scoring. Uses the identical decisions."""
import sys
from pathlib import Path
import numpy as np
from world38 import COHORT,ONSET,ROOT,H,M,read
import score38

def main():
    rows=[]
    for row in COHORT:
        seed=int(row['seed'])
        group='pilot' if row['group']=='pilot' else row['origin']
        _,a=read(ROOT/f'artifacts/pause_{seed}.zip')
        r,e=score38.reconstruct(a)
        act=a['act'][0]
        seen=act<2
        useful=(seen&(np.take_along_axis(e,(act%2)[:,:,None],axis=-1)[:,:,0]>0))
        pause=(seen[:M,:6].sum(1)>=2)&np.any(np.stack([
              (~seen[:M,j:j+4].any(1))&(seen[:M,:j].sum(1)<20) for j in range(6,15)]),axis=0)
        for k,start in enumerate(ONSET):
            i=slice(M*(k+1),M*(k+2))
            for length in (6,9,12):
                span=slice(start-1,start-1+length)
                count=seen[i,span].sum(1)
                ok=useful[i,span].any(1)
                rows.append(dict(group=group,seed=seed,onset=start,horizon=length,
                     episodes=M,no_trial=(count==0).sum(),one_or_two=((count>0)&(count<3)).sum(),
                     three_no_gain=((count>=3)&~ok).sum(),no_pause=((count>=3)&ok&~pause).sum(),
                     success=((count>=3)&ok&pause).sum()))
    score38.write('delay',rows)

if __name__=='__main__':
    if len(sys.argv)>1:
        score38.OUT=Path(sys.argv[1])
    main()
