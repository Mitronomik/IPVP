"""Exploratory paired contrast against an uninterrupted history at a single change.
The five post-change windows and the sign tests were selected after the registered run.
"""
from pathlib import Path
from math import comb
import json
import sys
import numpy as np
from recheck import t13

OFFSETS = (-12,0,16,32,48,64)


def signs(values):
    z = np.asarray(values)
    a,b = int((z>0).sum()),int((z<0).sum())
    n = a+b
    p = min(1.,2*sum(comb(n,k) for k in range(min(a,b)+1))/(2**n))
    return dict(positive=a,negative=b,zero=int(len(z)-n),p_sign=p,p_bonferroni=min(1.,15*p))


def aligned(root):
    worlds = ('strong','weak','null')
    data = {w:{j:[] for j in OFFSETS} for w in worlds}
    for seed in range(901001,901014):
        with np.load(Path(root)/'results'/f'events_{seed}.npz',allow_pickle=False) as z:
            drift = np.arange(192)-z['S'][:,None]
            paid = z['buy'].astype(bool)
            width,action = z['width'],z['action']
        # The first current reading cannot have been used to assign its own window.
        identical = drift<=0
        assert np.array_equal(width[:,0][:,identical],width[:,1][:,identical])
        assert np.array_equal(action[:,0,0][:,identical],action[:,1,0][:,identical])
        for offset in OFFSETS:
            mask = paid & (drift>=offset) & (drift<offset+12)
            assert mask.sum()==384
            for i,w in enumerate(worlds):
                a,b = width[i,0,mask].astype(int),width[i,1,mask].astype(int)
                data[w][offset].append(int((a-b).sum()))
    result = {}
    for w in worlds:
        result[w] = {}
        for j,values in data[w].items():
            record = t13(np.array(values)/384.)
            if j>=0:
                record.update(signs(values))
            result[w][str(j)] = record
    return result


if __name__=='__main__':
    print(json.dumps(aligned(sys.argv[1]),indent=2,allow_nan=False))
