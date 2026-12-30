"""Descriptive analysis on the locked H16 ledger. No fitting or changes to gates."""
from pathlib import Path
import sys
import json
import numpy as np


def describe(root):
    with np.load(Path(root)/'test.npz',allow_pickle=False) as archive:
        d = dict(archive)
    with np.load(Path(root)/'models.npz',allow_pickle=False) as archive:
        params = dict(archive)
    x,obs,t1 = d['x'],d['obs'],d['probe'][:,:,0]
    def choose(i,features):
        def p(key):
            return params[str(i)+'_'+key]
        z = (features-p('center'))/p('scale')
        u = np.concatenate((z,np.tanh(z @ p('hidden'))),axis=-1)
        return (u @ p('w')+p('b'))[...,0]>0
    early = np.stack([choose(i,np.concatenate(arr,axis=-1)) for i,arr in
                      enumerate([(x,),(x,obs),(x,t1)])],axis=-1).astype(int)
    start,stage,last = d['trace'][...,:3].astype(int).transpose(2,0,1)
    i,j = np.indices(last.shape)
    losses = (.8*d['current']+.2*d['old']+5.e-10*d['mac']).mean(-1)
    actual = losses[i,j,stage,last]
    def count(mask):
        return int(mask.sum())
    # Swap the final decision at equal expenditure, then separately refund the fee
    # and restore any extra updates. Negative changes in the loss mean a gain.
    def compare(mask,prior):
        prev = early[i,j,prior]
        before = losses[i,j,prior,prev]
        blind = losses[i,j,stage,prev]
        decision,resource = blind-actual,before-blind
        np.testing.assert_allclose(decision+resource,before-actual,rtol=0,atol=1.e-15)
        def contribution(v):
            return float(v[mask].sum()/actual.size)
        return dict(n=count(mask),lines=count(mask.any(1)),changes=count(mask&(prev!=last)),
                    fixes=count(mask&(decision>0)),breaks=count(mask&(decision<0)),
                    wins=count(mask&(before>actual)),losses=count(mask&(before<actual)),
                    decision=contribution(decision),resource=contribution(resource),
                    net=contribution(before-actual))
    paths = {(0,0):'direct',(1,1):'A',(2,2):'T',(1,3):'AT',(2,3):'TA',(2,4):'TT'}
    masks = {name:(start==a)&(stage==b) for (a,b),name in paths.items()}
    zero = np.zeros_like(stage)
    before_trial = np.where(start==1,1,0)
    report = dict(by_path={k:compare(v,zero) for k,v in masks.items()},
                  paid_vs_direct=compare(stage>0,zero),
                  trial_paths_vs_direct=compare(stage>=2,zero),
                  stop_before_first_trial=compare(stage>=2,before_trial),
                  stop_after_first_trial=compare(stage==4,np.full_like(stage,2)),
                  add_trial_after_A=compare(masks['AT'],np.ones_like(stage)))
    return report


if __name__=='__main__':
    print(json.dumps(describe(sys.argv[1]),indent=2,allow_nan=False))
