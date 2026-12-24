import csv,itertools
from collections import Counter
with open('support-X.csv') as f:r=list(csv.DictReader(f))
keys=set()
groups={}
for row in r:
    arch=row['architecture'];part=row['partition']
    key=arch,row['role'],int(row['index']),int(row['D']),part,int(row['start']),int(row['stop'])
    assert key not in keys
    keys.add(key)
    counts=Counter({k:int(row[k]) for k in ['source','donor','supported','unsupported','unchanged_control','candidates']})
    n=72 if arch=='split' else 108
    assert counts['candidates']==n and counts['unchanged_control']==108-n
    assert sum(counts[k] for k in ['source','donor','supported','unsupported'])==n
    assert abs(float(row['fraction'])-counts['supported']/n)<1e-12
    assert (row['status']=='SUPPORTED')==(counts['supported']>=60 and counts['supported']*10>=9*n)
    g=groups.setdefault((arch,part),Counter())
    g.update(counts)
    g['n']+=1
    g['pass']+=row['status']=='SUPPORTED'
expected=set()
for a,r,i,d,p in itertools.product(['seq','split'],['active','observer'],range(5),[1,2],['unit','group']):
    width=16 if a=='seq' else 48
    step=1 if p=='unit' else (8 if a=='seq' else 16)
    for k in range(0,width,step):expected.add((a,r,i,d,p,k,k+step))
assert expected==keys
for k,v in sorted(groups.items()):print(k,dict(v))
