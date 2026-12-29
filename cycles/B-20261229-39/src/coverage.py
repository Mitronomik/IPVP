"""Empirical first-contact audit. No simulated signals after the first hit."""
from pathlib import Path
import math,sys,csv
import numpy as np
from run39 import ROOT,COHORT

def coverage(row):
    with np.load(ROOT.parent/f"B-20261229-38/artifacts/pause_{row['parent']}.zip") as data:
        act=data['act'][0,:128,18:]<2
    g=int(np.rint(np.median(np.concatenate([np.diff(np.flatnonzero(z)) for z in act]))))
    assert str(g)==row['g']
    n=act.sum(1)
    group='pilot' if row['group']=='pilot' else row['origin']
    for p in range(4,17):
        for phase in range(p):
            match=np.arange(30)%p==phase
            k=match.sum()
            misses=~act[:,match].any(1)
            random=np.mean([math.comb(30-k,int(count))/math.comb(30,int(count)) for count in n])
            yield dict(group=group,seed=int(row['seed']),g=g,period=p,phase=phase,checks=n.mean(),
                       missed=misses.mean(),uniform=random,excess=misses.mean()-random)
