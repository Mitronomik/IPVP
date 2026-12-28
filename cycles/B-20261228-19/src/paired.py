"""Reuse the frozen 19 endpoints and export paired comparisons on the fresh panel."""
from pathlib import Path
import sys
import numpy as np
import metrics
from metrics import ROOT, POOL, csvout, ci, scores, read

def control(path):
    m,a = read(path)
    for k in list(a):
        if k.startswith('x_'):
            key = k[2:]
            if key in ('mse','side'):
                a[key] = np.concatenate([a[k],a[key][1:]])
            else:
                a[key] = a[k]
    return m,a

def run(root):
    metrics.panel('19R',root)
    try:
        metrics.read = control
        metrics.panel('19X',root)
    finally:
        metrics.read = read
    differences = []
    for info in POOL:
        file = ROOT/f"artifacts/rare_{info['seed']}.zip"
        vals = []
        for fn in (read,control):
            m,a = fn(file)
            s,_,_,_,mse,loss = scores(a)
            vals.append(dict(**{k:s[k] for k in ('mass_step','mass_stable','pair12','exchange_loss')},
                             stable=mse[0,0],two=mse[0,2],step=mse[0,4],balanced=mse[0,:5].mean(),
                             active_stable=loss[0,1],active_shift=loss[1,1]))
        differences.append(dict(panel=info['group']+info['origin'],seed=info['seed'],
                                **{k:vals[0][k]-vals[1][k] for k in vals[0]}))
    csvout(root/'paired.csv',differences)
    out = []
    for panel in ['main16','main16F','pilot16','pilot16F']:
        for metric in list(differences[0])[2:]:
            delta = [r[metric] for r in differences if r['panel']==panel]
            out.append(dict(panel=panel,metric=metric,positive=sum(x>0 for x in delta),**ci(delta)))
    csvout(root/'differences.csv',out)

if __name__=='__main__':
    run(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
