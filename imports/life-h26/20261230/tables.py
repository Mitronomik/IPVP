"""Recreate portable policy and contrast tables from summary.json."""
from pathlib import Path
import json
import csv

root = Path(__file__).resolve().parent
s = json.loads((root/'results/summary.json').read_text())
with (root/'policies.csv').open('w',newline='') as f,(root/'contrasts.csv').open('w',newline='') as g:
    w,c = csv.writer(f,lineterminator='\n'),csv.writer(g,lineterminator='\n')
    w.writerow(['panel','mode','J','accuracy_memory_physical','Brier','outside','hold'])
    c.writerow(['panel','contrast','mean','low','high','p','holm','passed'])
    for p in ('test','confirm'):
        a = s[p]
        for k in a['J']:
            w.writerow([p,k]+[a[n][k] for n in ('J','accuracy','Brier','outside','hold')])
        for k,v in a['tests'].items():
            c.writerow([p,k]+[v[n] for n in ('mean','low','high','p','holm')]+[str(v['passed']).lower()])
