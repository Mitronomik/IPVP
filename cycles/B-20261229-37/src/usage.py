"""Descriptive decomposition of the network's chosen actions, including idle A."""
from pathlib import Path
import sys
import numpy as np
from market import read,COHORT,ROOT,pool,H,NAMES
from agent import rollout
import score37

def main():
    rows=[]
    for row in COHORT:
        seed=int(row['seed'])
        group='pilot' if row['group']=='pilot' else row['origin']
        _,a=read(ROOT/f'artifacts/budget_{seed}.zip')
        p=pool({k[6:]:v for k,v in a.items() if k.startswith('cases_')})
        t={k:a[k] for k in ['tape','pair','key','life','jobs']}
        b=rollout(p,t,'logged',schedule=a['act'][0])
        assert np.array_equal(b['expected'].sum(1),a['expected'][0])
        scene=a['regime']
        for k,idx in [('primary',scene<4),('noise',scene==5),('equal',scene==4)]:
            acts=b['act'][idx]
            use=acts==2
            active=b['stock'][idx]>0
            origin=b['origin'][idx]//192
            add=b['acquired'][idx].astype(bool)
            rows.append(dict(group=group,seed=seed,subset=k,total=acts.size,
                new=(acts==0).sum(),review=(acts==1).sum(),orders=use.sum(),
                from_new=(use&(origin==0)).sum(),from_review=(use&(origin==1)).sum(),
                idle=(use&~active).sum(),replaced=(add&active).sum(),admitted=add.sum(),
                value_new=np.sum(b['expected'][idx]*(origin==0))/acts.size,
                value_review=np.sum(b['expected'][idx]*(origin==1))/acts.size))
    score37.write('usage',rows)

if __name__=='__main__':
    if len(sys.argv)>1:
        score37.OUT=Path(sys.argv[1])
    main()
