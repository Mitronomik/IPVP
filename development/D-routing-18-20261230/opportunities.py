"""Descriptive post-hoc counts from archived D-routing-18 arrays. No new tests."""
import csv
from pathlib import Path
import sys
import numpy as np


def describe(z):
    for sample in ['test','confirm']:
        prefix = sample+'_'
        a,b = z[prefix+'prior'],z[prefix+'post']
        eligible,paid = z[prefix+'available'],z[prefix+'paid']
        panel,margin = z[prefix+'panel'],z[prefix+'margin']
        for decision,valid in [('paid',paid),('skipped',eligible & ~paid)]:
            for start in range(2):
                for end in range(2):
                    mask = valid & (a==start) & (b==end)
                    if not mask.any():
                        continue
                    change = panel[:,:,1,start][mask]-panel[:,:,1,end][mask]
                    vs_free_F = panel[:,:,0,0][mask]-panel[:,:,1,end][mask]
                    yield dict(sample=sample,decision=decision,prior='FG'[start],
                               after_probe='FG'[end],n=int(mask.sum()),
                               revision_helps=int((change>0).sum()),
                               revision_hurts=int((change<0).sum()),
                               purchase_helps=int((margin[mask]>0).sum()),
                               mean_revision=float(change.mean()),
                               mean_purchase=float(margin[mask].mean()),
                               beats_free_F=int((vs_free_F>0).sum()),
                               mean_vs_free_F=float(vs_free_F.mean()))


if __name__=='__main__':
    source,dest = map(Path,sys.argv[1:])
    with np.load(source,allow_pickle=False) as data:
        rows = list(describe(data))
    with dest.open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
