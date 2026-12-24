"""Descriptive intervals over the 16 separate fits. No use of episode count as sample size."""
import csv
import numpy as np
from scipy.stats import t
with open('results/criteria.csv') as f:rows=list(csv.DictReader(f))
assert len(rows)==16
with open('results/intervals.csv','w',newline='') as f:
    w=csv.writer(f,lineterminator='\n');w.writerow(['metric','mean','low','high','minimum','maximum'])
    for k in ('drop','probe','probe_stable','changed_after','other_changed','unchanged','paired_cue'):
        x=np.array([float(r[k]) for r in rows])
        h=t.ppf(.975,15)*x.std(ddof=1)/4
        w.writerow([k,x.mean(),x.mean()-h,x.mean()+h,x.min(),x.max()])
