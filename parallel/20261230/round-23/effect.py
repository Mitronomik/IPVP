"""Post hoc D46-style separation of score, decision and realized one-step value."""
import json
from pathlib import Path
import sys
import numpy as np


def describe(d,p):
    i = np.arange(128)[:,None]
    w = np.array([8,9])[None,:]
    t = d['switch'][:,None]+6
    value = p['score'][:,:,:,0].mean(-1)
    choose = p['buy'][:,:,:,0]
    changed = choose[...,1]!=choose[...,0]
    assert not (changed&(p['tokens']==0)).any()
    # H22 route forecasts occupy columns 29:33 of the fixed base, scaled by 100.
    scores = p['base'][:,:,29:33]
    free = (scores[...,0]<0).astype(int)
    paid = 2+np.argmin(scores[...,1:],axis=-1)
    active = d['action'][i,w,t-1,5]
    assert d['modes'][5]=='clock'
    def bill(q):
        offer = d['proposal'][i,w,t,q]
        after = np.where(offer<0,active,offer)
        return d['loss'][i,w,t,after]+.0006*(q>=2)+.00025*(after!=active)
    options = np.stack((bill(free),bill(paid)),axis=-1)
    actual = np.take_along_axis(options,choose.astype(int),axis=-1)
    advantage = np.column_stack((actual[:,0,1]-actual[:,0,0],actual[:,1,0]-actual[:,1,1]))
    counts = dict(positions=int(advantage.size),eligible=int((p['tokens']>0).sum()),
            score_changed=int((np.abs(value[...,1]-value[...,0])>1.e-10).sum()),
            purchase_changed=int(changed.sum()),aligned_better=int((advantage>1.e-12).sum()),
            aligned_worse=int((advantage<-1.e-12).sum()),mean_aligned_advantage=float(advantage.mean()))
    assert counts['aligned_better']+counts['aligned_worse']<=counts['purchase_changed']
    counts['by_world'] = {}
    for j,key in enumerate(('quiet','hidden')):
        x = advantage[:,j]
        counts['by_world'][key] = dict(changed=int(changed[:,j].sum()),
                    better=int((x>1.e-12).sum()),worse=int((x<-1.e-12).sum()),mean=float(x.mean()))
    return counts


def report(root):
    results = {}
    for part in ('test','confirm'):
        with np.load(root/(part+'.npz')) as file, np.load(root/(part+'-probe.npz')) as probe:
            results[part] = describe(dict(file),dict(probe))
    return results


if __name__=='__main__':
    if len(sys.argv)!=2 or not __debug__:
        raise SystemExit('python3 -B effect.py LIFE_RESULTS')
    print(json.dumps(report(Path(sys.argv[1])),indent=2,allow_nan=False))
