"""Descriptive audit after opening the results. Reuse existing independent flips."""
from metrics import ROOT, POOL, csvout, ci, read, path
import numpy as np
from pathlib import Path
import sys

def run(root):
    rows=[]
    for i,info in enumerate(POOL):
        for series in ['19','19R','19X']:
            m,a=read(path(i) if series=='19' else ROOT/f"artifacts/rare_{info['seed']}.zip")
            k='x_' if series=='19X' else ''
            sign=np.array([-1,1])
            y=(a[k+'prediction']-.5)*sign
            flip=a['reports'][3]!=a['reports'][0]
            actual=flip[:12].any(0)
            first=np.argmax(flip,axis=0)[actual]
            world,channel=np.nonzero(actual)
            false=(y[3,first,world,channel]<0)
            reference=(y[0,first,world,channel]<0)
            rr=(y[3,11]>0)&(y[4,11]<0)
            after=first+4
            rows.append(dict(panel=info['group']+info['origin'],seed=info['seed'],series=series,
                flips=int(flip.sum()),readings=flip.size,exposed=int(actual.sum()),total=actual.size,
                first_error=false.mean(),matched_no_flip=reference.mean(),
                four_later=(y[3,after,world,channel]<0).mean(),
                noise_err12=(y[3,11][actual]<0).mean(),
                pair_noise12=rr[actual].mean(),pair_all12=rr.mean(),
                mass_noise12=a[k+'old_mass'][3,11][actual].astype(float).mean(),
                mass_stable12=a[k+'old_mass'][0,11][actual].astype(float).mean(),
                both=int(next_score(root,series,i))))
    csvout(root/'noise.csv',rows)
    summary=[]
    for s in ['19','19R','19X']:
        for group in ['main16','main16F','pilot16','pilot16F']:
            subset=[r for r in rows if r['panel']==group and r['series']==s]
            for metric in list(rows[0])[7:]:
                v=[r[metric] for r in subset]
                summary.append(dict(series=s,panel=group,metric=metric,**ci(v)))
    csvout(root/'noise_means.csv',summary)
def next_score(root,s,i):
    import csv
    with open(root/s/'scores.csv') as f:
        row=list(csv.DictReader(f))[i]
    return int(row['passed'])*int(row['transfer'])
if __name__=='__main__':
    run(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
