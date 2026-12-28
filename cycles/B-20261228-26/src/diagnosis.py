"""Descriptive decomposition of extra checks by number of initial failures."""
import csv, sys
from pathlib import Path
import numpy as np
from world import ROOT, POOL, read
from metrics import write

dest = Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results'
rows = []
for name in ['loop','single']:
    for info in POOL:
        seed = info['seed'] + 50000*(name=='single')
        _,d = read(ROOT/f'artifacts/{name}_{seed}.zip')
        h = d['history'].sum(2).max(1)
        for tag in ['active','rule']+(['frozen_active'] if name=='single' else []):
            plan = d[tag+'_plan']
            loc = d[tag+'_loc']
            for m,mode in enumerate('IWTN'):
                for level in range(5):
                    ids = np.where((h==level)&(np.arange(len(h))%4==m))[0]
                    rows.append(dict(series=name,group=info['group'],origin=info['origin'],seed=seed,
                        policy=tag,mode=mode,max_failures=level,cases=len(ids),
                        checked=int((plan[ids]<10).sum()),edits=int((loc[ids]<5).sum()),
                        on_target=int((loc[ids]==d['fault'][ids//4]).sum())))
write(dest/'failure_counts.csv',rows)
for name,tag in [('loop','active'),('single','active'),('single','frozen_active'),('single','rule')]:
    for mode in 'NI':
        sub = [r for r in rows if (r['series'],r['policy'],r['mode'],r['group'],r['origin'])==
               (name,tag,mode,'main','16')]
        assert sum(r['cases'] for r in sub)==3328
        print(name,tag,mode,'(cases, checked, edits) by max failures 0 to 4',
            [tuple(sum(r[k] for r in sub if r['max_failures']==f)
             for k in ('cases','checked','edits')) for f in range(5)])
