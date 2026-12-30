"""B53A diagnostic. Exhaust shapes separately for each prefix under the original goal."""
import numpy as np
import pandas as pd
from run53 import ROOT,COHORT,KNOWN,TRAIN,VALID,logs,prior,a
from score51 import panel


def risk(tasks,group,shape):
    m,freq,w,target = group
    residual = (freq*tasks.value(m,*shape)).sum(1)-target
    return w.dot(residual**2)


def main():
    rows = []
    for row in COHORT:
        seed = int(row['seed'])
        nets,g,actions,base,_ = prior(seed)
        tr = logs(seed,520,TRAIN,nets,g,actions,base['train_hash'])
        va = logs(seed,521,VALID,nets,g,actions,base['valid_hash'])
        for t,v in zip(a.prepare(*tr[:3]),a.prepare(*va[:3]),strict=True):
            m = t[0]
            options = [(d,b,r) for d in range(1,m+1) for b in range(1,m+1)
                       for r in range(max(0,d+b-m),min(d,b)+1)]
            values = np.array([risk(tr[0],t,z) for z in options])
            for label,idx in [('free',range(len(options))),
                              ('disjoint',[i for i,z in enumerate(options) if z[2]==0])]:
                # Tie-break to the first shape up to floating point noise.
                limit = min(values[i] for i in idx)+1e-14
                i = next(i for i in idx if values[i]<=limit)
                d,b,r = options[i]
                rows.append(dict(panel=panel(row),seed=seed,m=m,search=label,
                    proposal_count=len(idx),decision=d,verification=b,shared=r,
                    training=values[i],validation=risk(va[0],v,options[i])))
    frame = pd.DataFrame(rows)
    frame.to_csv(ROOT/'A/results/shapes.csv',index=False)
    print(frame.query("panel=='main16'").groupby(['m','search'])[['training','validation','shared']].mean())
    print(frame.query("panel=='main16' and search=='free'").groupby('m').shared.agg(lambda x:(x>0).sum()))


if __name__=='__main__':
    main()
