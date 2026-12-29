"""Descriptive decomposition after reading results. Keep net's own past for one decision."""
import json
from pathlib import Path
import sys
import numpy as np
from audit12 import M, W, P, prev


def estimates(x):
    assert len(x)==13
    mu = float(np.mean(x))
    d = 2.1788128296634177*float(np.std(x,ddof=1))/np.sqrt(13)
    return dict(mean=mu,low=mu-d,high=mu+d)


def inspect(d):
    paid = d['buy']
    i,t = np.where(paid)
    toss = d['coin'][i,t]
    low = d['confidence'][i,t]<.75
    truth = d['phase'][i,t]
    base = d['L'][i,t]
    A,B = d['A'][0,i,t],d['B'][0,i,t]
    changed = t>=d['S'][i]
    post = (t>=d['F'][i]) & (t<d['F'][i]+76)
    data = {}
    for m in (1,2):
        role = d['start'][i] ^ (changed if m==1 else (changed & (t<d['F'][i])))
        def signal(address):
            return np.where(address==role,A,B)
        def points(address):
            return (np.where(low,signal(address),base)==truth).astype(int)
        act = d['action'][0,m,0,i,t]
        width = d['width'][0,m,i,t]
        obs = np.where(signal(act)==truth,1,-3)*np.where(low==(act==0),1,-1)
        features,rec = prev.a10.windows(obs,i,toss)
        short,med,long = features[:,8:11].T
        rule = np.where((short*long<0)&(med*long<0),4,32)
        row = {}
        for tag,length in [('rule',rule),('w32',np.full_like(width,32))]:
            ref = rec[np.arange(len(i)),np.searchsorted([4,12,32],length)]
            full = d['action'][0,m,P.index(tag),i,t]
            immediate = points(act)-points(ref)
            past = points(ref)-points(full)
            row[tag+'_width_match'] = float((width==length)[post].mean())
            row[tag+'_address_match'] = float((act==ref)[post].mean())
            for key,contrast in [('immediate',immediate),('past',past),('total',immediate+past)]:
                # The unpaid half contributes zero by construction.
                row[tag+'_'+key] = float(contrast[post].mean()/2)
            for k in (4,12,32):
                row[f'{tag}_by_{k}'] = float((immediate*(width==k))[post].mean()/2)
            np.testing.assert_allclose(sum(row[f'{tag}_by_{k}'] for k in (4,12,32)),
                                       row[tag+'_immediate'],atol=1e-14)
        data[M[m]] = row
    return data


def run(folder):
    lines = []
    summary = json.loads((folder/'summary.json').read_text())['worlds'][W[0]]['estimates']
    for seed in range(941201,941214):
        a,b = [inspect(prev.a4.data(folder/f'events_{k}.npz')) for k in (seed,seed+20000)]
        lines.append({m:{key:.5*(value+b[m][key]) for key,value in row.items()} for m,row in a.items()})
    out = {m:{k:estimates([x[m][k] for x in lines]) for k in row} for m,row in lines[0].items()}
    for m in out:
        for tag in ('rule','w32'):
            for k in ('mean','low','high'):
                prev.close(out[m][tag+'_total'][k],summary[m+'_vs_'+tag][k])
    return out


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))
