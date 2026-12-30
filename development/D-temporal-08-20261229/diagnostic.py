"""Descriptive audit of the environment and numerical stability of a blind-policy tie."""
import json
from pathlib import Path
import numpy as np
import torch

import time8 as m


def margins(folder):
    counts = np.zeros((2,2,4),int)
    for seed in m.SEEDS:
        with np.load(folder/f'events_{seed}.npz',allow_pickle=False) as z:
            for j,low in enumerate((True,False)):
                use = z['buy'] & ((z['confidence']<.75)==low)
                for k,tag in enumerate(('A','B')):
                    tip = z[tag][0]
                    counts[j,k] += [use.sum(), (use&(tip==z['phase'])).sum(),
                                    (use&(tip!=z['L'])).sum(), (use&(z['L']==z['phase'])).sum()]
    assert np.array_equal(counts.sum(0)[0],counts.sum(0)[1])
    return {name:{tag:dict(paid=int(r[0]),right=int(r[1]),clash=int(r[2]),L_right=int(r[3]))
                  for tag,r in zip(('A','B'),v)} for name,v in
            zip(('low','high','total'),[counts[0],counts[1],counts.sum(0)])}


@torch.no_grad()
def near(folder):
    with np.load(folder/'events_880801.npz',allow_pickle=False) as z:
        d = dict(z)
    with np.load(folder/'weights_880801.npz',allow_pickle=False) as z:
        model = m.network()
        model.load_state_dict({k:torch.from_numpy(z['blind_'+k]) for k in model.state_dict()})
        model.eval()
    np.testing.assert_array_equal(m.roll(d,'blind',model),d['action'][:,:,1])
    step,r = 157,53
    paid = np.flatnonzero(d['buy'][:,step])
    addr = np.stack([m.old.address(d,k) for k in (False,True)])
    # Exact batch shape and order from the original PyTorch run, direct counts.
    items = []
    for w in range(2):
        for mode in range(2):
            for row in paid:
                prev = np.flatnonzero(d['buy'][row,:step])
                chosen = d['action'][w,mode,1,row,prev]
                obs = np.where(chosen==addr[mode,row,prev],d['A'][w,row,prev],d['B'][w,row,prev])
                tokens = 8*chosen+(obs==d['L'][row,prev])+2*(obs==d['phase'][row,prev])
                arr = [np.bincount(tokens[-k:],minlength=16).reshape(2,8) for k in (4,12,32)]
                items.append(np.stack(arr,axis=1))
    v = (np.array(items,dtype=np.float32)/m.old.SCALE).reshape(-1,2,24)
    inp = np.vstack([v.reshape(-1,48),v[:,::-1].reshape(-1,48)])
    i = 3*len(paid)+np.flatnonzero(paid==r)[0]
    a,b = model(torch.Tensor(inp)).numpy().reshape(2,-1)[:,i]
    actual = d['action'][1,1,1,r,step]
    tie = d['coin'][r,step]
    assert actual==(tie if a==b else int(b>a))
    return dict(seed=880801,world='null',mode='change',tag='blind',trajectory=r,step=step,
                logits=[float(a),float(b)],tie_bit=int(tie),paid_address=int(actual))


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out = Path(__file__).resolve().parent/'results'
    print(json.dumps(dict(margins=margins(out),numerical=near(out)),indent=2))
