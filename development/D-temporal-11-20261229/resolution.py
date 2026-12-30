"""Exploratory paired analysis by direction of the instantaneous width discrepancy."""
from pathlib import Path
import json
import sys
import numpy as np
from audit11 import SEEDS,W,a4,masks


def interval(values):
    mean = float(np.mean(values))
    half = 2.178813*float(np.std(values,ddof=1))/np.sqrt(13)
    return dict(mean=mean,low=mean-half,high=mean+half)


def breakdown(d,w):
    role = d['start'][:,None]^(np.arange(192)>=d['S'][:,None])
    paid = d['buy']
    stable,single = d['width'][w].astype(int)
    delta = stable-single
    a = d['action'][w,1,0]
    b = d['action'][w,1,5]
    def hit(address):
        tip = np.where(address==role,d['A'][w],d['B'][w])
        return (np.where(paid&(d['confidence']<.75),tip,d['L'])==d['phase']).astype(int)
    gain = hit(a)-hit(b)
    assert (a[delta==0]==b[delta==0]).all()
    result = {}
    for key,mask in masks(d).items():
        g = mask&paid
        short,long = delta>0,delta<0
        row = dict(shorter=short[g].mean(),longer=long[g].mean(),identical=(delta[g]==0).mean(),
                   abs_difference=np.abs(delta[g]).mean(),switch_address=(a[g]!=b[g]).mean(),
                   shorter_gain=(gain*short)[mask].mean(),longer_gain=(gain*long)[mask].mean(),
                   current_gain=gain[mask].mean())
        assert np.isclose(row['current_gain'],row['shorter_gain']+row['longer_gain'])
        result[key] = row
    return result


def summarize(folder):
    lines = {w:[] for w in W}
    for seed in SEEDS:
        two = [a4.data(folder/f'events_{k}.npz') for k in (seed,seed+20000)]
        for w,world in enumerate(W):
            left,right = [breakdown(d,w) for d in two]
            lines[world].append({k:{i:.5*(x+right[k][i]) for i,x in row.items()} for k,row in left.items()})
    return {world:{k:{i:interval([r[k][i] for r in rows]) for i in metrics}
                   for k,metrics in rows[0].items()} for world,rows in lines.items()}


if __name__=='__main__':
    print(json.dumps(summarize(Path(sys.argv[1])),indent=2,allow_nan=False))
