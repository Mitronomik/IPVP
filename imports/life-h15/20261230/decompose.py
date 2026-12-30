"""Descriptive partition and per-situation ledger, computed after H15-M."""
import csv
import json
from pathlib import Path
import numpy as np


def data(root,k):
    with np.load(root/(k+'.npz'),allow_pickle=False) as z:
        return dict(z)


def rows(root):
    d,a = data(root,'test'),data(root,'decisions')
    details = []
    for i,ids in enumerate(d['seeds']):
        for j,context in enumerate(('000-0','111-1','110-0','001-1','111-0')):
            arm,net,no = (int(a[k][i,j]) for k in ('original','adjusted','restricted'))
            costs = np.stack([d[k][i,j][[4,5,6,3]] for k in ('current','old','mac')])
            v = np.average(costs[:2],axis=0,weights=[.8,.2])+costs[2]*5.e-10
            v[:,0] += 5e-6
            y,tail = v.mean(-1),v[:,3:].mean(-1)
            g,h = [c[:3].min()-c[3] for c in (y,tail)]
            kind = 'benefit' if min(g,h)>.0001 else 'harm' if max(g,h)<-.0001 else 'uncertain'
            details.append(dict(source=int(ids[0]),line=int(ids[1]),stream=int(ids[2]),context=context,
                                width=int(d['x'][i,j,0]),rate=float(d['x'][i,j,1]),category=kind,
                                grow_gain=g,grow_tail=h,prior=arm,adjusted=net,restricted=no,best=int(y.argmin()),
                                learn=y[0],memory=y[1],experience=y[2],grow=y[3],
                                improve=y[arm]-y[net],increment=y[no]-y[net]))
    return details


def describe(details):
    report = {}
    for kind in ('benefit','harm','uncertain'):
        group = [r for r in details if r['category']==kind]
        report[kind] = dict(n=len(group),before=sum(z['prior']==3 for z in group),
                            after=sum(z['adjusted']==3 for z in group),
                            avg_gain=sum(z['improve'] for z in group)/len(group),
                            contribution=sum(z['improve'] for z in group)/len(details),
                            incremental=sum(z['increment'] for z in group)/len(details))
    return report


if __name__=='__main__':
    base = Path(__file__).resolve().parent
    records = rows(base/'matched')
    summary = describe(records)
    expected = json.loads((base/'matched'/'summary.json').read_text())
    for k,target in [('contribution','original'),('incremental','restricted')]:
        np.testing.assert_allclose(sum(r[k] for r in summary.values()),expected['tests'][target]['mean'],atol=1.e-14)
    with (base/'matched_cases.csv').open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(records[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)
    (base/'decomposition.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
