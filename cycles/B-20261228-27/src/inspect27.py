"""Descriptive cost and trace audit. The first five main sets are shown without filtering."""
from pathlib import Path
import sys
import numpy as np
from active27 import ROWS, HERE, path, read
from metrics import write

dest=Path(sys.argv[1]) if len(sys.argv)>1 else HERE/'results'
records=[]
examples=[]
for row in ROWS:
    meta,d=read(path(row))
    n=len(d['fault'])
    k=np.arange(0,n*5,5)
    rec=dict(group=row['group'],origin=row['origin'],seed=meta['seed'])
    for j,label in [(0,'I'),(1,'W'),(2,'Im'),(3,'Wm'),(4,'N')]:
        i=k+j
        for arm in ('active','auto'):
            for tag in ('first','second'):
                rec[label+'_'+arm+'_'+tag]=int((d[arm+'_'+tag][i]>=0).sum())
        rec[label+'_changed_action']=int((d['active_action'][i]!=d['auto_action'][i]).sum())
        rec[label+'_lost_probe']=int(((d['auto_plan'][i]>=0)&(d['active_plan'][i]<0)).sum())
        rec[label+'_avoided_edit']=int(((d['candidate'][i]!=5)&(d['active_action'][i]!=2)).sum())
        if row==ROWS[7]:
          for number in range(5):
            z=j+5*number
            f=d['fault'][number]
            plan=int(d['legacy_plan'][z])
            def fmt(a):
                return ' '.join(map(str,a.tolist()))
            examples.append(dict(seed=meta['seed'],set_index=number,mode=label,
                fault=int(f),legacy_candidate=int(d['candidate'][z]),
                old_history_failures=int(d['history'][z,f].sum()),
                legacy_plan=plan,old_check_failures=int(d['offers'][z,plan//2,plan%2].sum()) if plan<10 else -1,
                first=int(d['active_first'][z]),counts1=fmt(d['active_obs1'][z]),
                second=int(d['active_second'][z]),counts2=fmt(d['active_obs2'][z]),
                plan=int(d['active_plan'][z]),independent=int(d['active_free'][z]),
                new_failures=int(d['active_answer'][z]).bit_count() if d['active_plan'][z]>=0 else -1,
                action=int(d['active_action'][z]),changed_weights=int((d['post'][z]!=d['pre'][z]).sum()),
                hidden_action=int(d['hidden_action'][z])))
    records.append(rec)
write(dest/'costs.csv',records)
write(dest/'example.csv',sorted(examples,key=lambda r:r['set_index']))
print('Main group raw counts')
for key in list(records[0])[3:]:
    print(key,sum(r[key] for r in records[7:20]))
