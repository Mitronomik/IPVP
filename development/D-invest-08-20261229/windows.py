"""Descriptive timing decomposition of fixed records after exam, no resimulation."""
import csv, numpy as np
from collections import defaultdict
rows=[]
for s in (71,83,97):
    for onset in (9,17,25):
        for length in (6,12):
            with np.load(f'raw/exam{s}_t{onset}_{length}.npz') as u:
                for method in ('own','reactive','D07','sham','evenK','randomK'):
                    r,a=u['route_'+method].transpose(2,0,1)
                    i=onset-1;j=i+length
                    rows.append(dict(seed=s,onset=onset,duration=length,method=method,
                             before=r[:,:i].sum(1).mean(),during=r[:,i:j].sum(1).mean(),after=r[:,j:].sum(1).mean(),
                             edits_during=a[:,i:j].sum(1).mean(),no_probe=(~r[:,i:j].any(1)).mean(),
                             early=r[:,i:i+4].any(1).mean(),exhausted=(r[:,:j].sum(1)==12).mean()))
with open('results/timing_detail.csv','x') as out:
    w=csv.DictWriter(out,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
for length in (6,12,None):
    for meth in ('own','reactive','D07','sham'):
        sel=[r for r in rows if (length==None or r['duration']==length) and r['method']==meth]
        print(length,meth,{i:round(float(np.mean([r[i] for r in sel])),5) for i in list(rows[0])[4:]})
