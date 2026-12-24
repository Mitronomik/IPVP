"""Reconcile total resource charges, terminal receipts and independent counts."""
import csv,math
from pathlib import Path
import numpy as np
def table(path):return list(csv.DictReader(open(path)))
def write(name,data):
    with open(name,'w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=data[0],lineterminator='\n')
        out.writeheader();out.writerows(data)
primary=table('results/training.csv')
second=table('separated/results/training.csv')
extra=table('long/results/training.csv')
assert [sum(int(a['episodes']) for a in b) for b in [primary,second,extra]]==[16*5400*128,16*6000*128,16*4200*128]
for a in primary+second:
    paid=a['open']=='1'
    if not paid:assert float(a['gross'])==.75*int(a['episodes'])
    cost=0 if not paid and a['role'] in ['neutral','ledger'] else int(a['purchases'])*.04
    assert abs(float(a['gross'])-cost-float(a['net']))<1e-8
for a in extra:assert abs(.75*int(a['episodes'])-.04*int(a['purchases'])-float(a['net']))<1e-8
for a in primary+second+extra:
    assert sum(int(a[k]) for k in ['new','repeat','noise','skip'])==int(a['one_missing'])
    assert sum(int(a[k]) for k in ['new','repeat','noise','known_buy'])==int(a['purchases'])
first=[a for a in second if a['role']=='switch' and a['open']=='0']
intervals=[]
for j,items in [(600,first)]+[(j,[a for a in extra if int(a['end'])==j]) for j in (900,1200,1800,2400,3600,4800)]:
    counts={k:sum(int(a[k]) for a in items) for k in ['episodes','one_missing','new','repeat','noise','skip','known_buy','purchases']}
    intervals.append(dict(end_per_network=j*128,**counts,cost=f"{.04*counts['purchases']:.2f}",rate_when_missing=counts['new']/counts['one_missing']))
write('long/results/expenditure.csv',intervals)
def same(path):return [a for a in table(path) if a['role']=='switch' and a['mode']=='blind']
for a,b in zip([x for x in same('separated/results/individual.csv') if x['step']=='1800'],
               [x for x in same('long/results/individual.csv') if x['step']=='600'],strict=True):
    assert all(a[k]==b[k] for k in a if k!='step')
for path in ['.','separated','long']:
    for name in ['replay','training']:
        lines=Path(path,'audit',name+'.log').read_text().splitlines()
        assert len(set(lines))==len(lines)==16
for root in ['.','separated']:
    m=table(root+'/results/individual.csv')
    for role,mode,step in [('mixed','locked',1200),('ledger','locked',1200),('switch','blind',1800)]:
        sub=[a for a in m if a['role']==role and a['mode']==mode and int(a['step'])==step]
        print(root,role,mode,step,'joint',sum(int(a['joint']) for a in sub),'of',len(sub))
print('episodes including continuations',sum(int(a['episodes']) for a in primary+second+extra))
print('post-switch',sum(a['episodes'] for a in intervals),'paid',sum(a['purchases'] for a in intervals),
    'new',sum(a['new'] for a in intervals),'cost',.04*sum(a['purchases'] for a in intervals))
