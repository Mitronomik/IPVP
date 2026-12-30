"""Descriptive aggregates of the saved primary tables."""
from core import *
check()
def group(name,keys):
    groups={}
    for row in rows(name):
        key=tuple(row[k] for k in keys)
        groups.setdefault(key,[]).append(row)
    for k,data in groups.items():yield dict(zip(keys,k)),data
def avg(data,k):return np.mean([float(r[k]) for r in data])
def total(data,k):return sum(int(r[k]) for r in data)
for name,keys in [('diag_mean',['arm','T','lag','branch']),('timing',['arm','T','k','lag','branch'])]:
    write(name,[dict(**meta,**{k:avg(data,k) for k in ['choose_T','right','pT','benchmark_T']})
                for meta,data in group('diagnostic',keys)])
res=[]
for meta,data in group('paired_diag',['arm','T','lag']):
    n=total(data,'n');pre=total(data,'pre')
    res.append(dict(**meta,n=n,pre=pre,**{k:total(data,k)/n for k in ('keep','change','respond','both','joint')},
             **{k+'_rate':total(data,k)/pre if pre else '' for k in ('pre_keep','pre_change','joint')},
             paused_T=total(data,'paused_T')/n if meta['lag']=='2' else '',
             proc_vs_pause=total(data,'proc_vs_pause')/n if meta['lag']=='2' else ''))
write('pair_mean',res)
write('age',[dict(**m,**{k:avg(d,k) for k in ('old','fresh','changed','advantage_fresh')})
             for m,d in group('placement',['arm','T','decision','earlier','later'])])
data=[]
for a in ARMS:
    for s in SEEDS:
        rr=[r for r in rows(f'curves{a}{s}') if r['world']=='8' and r['policy']=='native']
        data.append(dict(arm=a,seed=s,address=avg(rr,'address'),success=avg(rr,'success')))
    data.append(dict(arm=a,seed='all',address=avg(data[-5:],'address'),success=avg(data[-5:],'success')))
write('noise',data)
