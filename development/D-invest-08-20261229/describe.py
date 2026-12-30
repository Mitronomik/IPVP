"""Descriptive equal-weight summaries. Keep seed and world rows in original tables."""
import csv,collections
import numpy as np
def group(name,fn,fields):
    d=collections.defaultdict(list)
    for r in csv.DictReader(open('results/'+name+'.csv')):
        k=fn(r)
        if k:d[k].append(r)
    with open('results/'+name+'_mean.csv','x') as out:
        w=csv.writer(out);w.writerow(['condition','series','n_rows',*fields])
        for (c,m),rows in d.items():
            vals=[np.mean([float(r[k]) for r in rows]) for k in fields]
            w.writerow([c,m,len(rows),*vals])
            print(c,m,len(rows),np.round(vals,5))
def typ(r):
    n=r['world']
    return 'long' if n.startswith('long') else 'short' if n.startswith('t') else n
group('summary',lambda r:(typ(r),r['method']),['cost','observed','queries','useful','harmful'])
group('pairs',lambda r:(typ(r),r['window']),['continuing','temporary','difference','fixed_difference','brier','calendar','continuing_checks','temporary_checks','check_difference','exhausted','first4probe'])
