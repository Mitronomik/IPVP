"""Diagnostic after audit09. Rebuild step 97 from raw histories in the original precision."""
from pathlib import Path
import sys
import numpy as np
import torch
from audit09 import EIGHT, a4


def check(folder):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    d = a4.data(folder/'events_890906.npz')
    weights = a4.data(EIGHT/'results'/'weights_880806.npz')
    t = 97
    batch, expected, coins, cases = [],[],[],[]
    for w in range(3):
        for m,changes in enumerate([[],[1],[0,1,2]]):
            for i in np.flatnonzero(d['buy'][:,t]):
                paid = np.flatnonzero(d['buy'][i,:t])
                addr = d['action'][w,m,1,i]
                role = np.full(t,d['start'][i])
                for j in changes:
                    role[d['times'][i,j]:] ^= 1
                tip = np.where(role[paid]==addr[paid],d['A'][w,i,paid],d['B'][w,i,paid])
                hit,match = tip==d['phase'][i,paid],tip==d['L'][i,paid]
                token = 8*addr[paid]+2*hit+match
                feats = []
                for n in (4,12,32):
                    count = np.bincount(token[-n:],minlength=16).astype(np.float32)
                    feats.append(count.reshape(2,8)/np.sqrt(np.float32(n)))
                if w==2 and m<2 and i==9:
                    cases.append((len(batch),m))
                batch.append(np.hstack(feats))
                expected.append(addr[t])
                coins.append(d['coin'][i,t])
    assert len(cases)==2 and len(batch)==288
    x = torch.from_numpy(np.concatenate([batch,np.asarray(batch)[:,::-1]]).reshape(-1,48))
    for k in ('0','2','4'):
        keys = ['blind_'+k+'.'+s for s in ('weight','bias')]
        x = torch.nn.functional.linear(x,*(torch.from_numpy(weights[name]) for name in keys))
        if k!='4':
            x = x.tanh()
    a,b = x.numpy().reshape(2,-1)
    for k,m in cases:
        print('890906 null',('stable','single')[m],'blind row 9 step 97',
              'float32 logits',float(a[k]),float(b[k]),'coin',coins[k],'chosen',expected[k])
    np.testing.assert_array_equal(np.where(a==b,coins,a<b),expected)
    print('All 288 decisions reproduced in float32 for this batch.')


if __name__=='__main__':
    if len(sys.argv)!=2 or not __debug__:
        raise ValueError('python3 ties09.py RESULTS')
    check(Path(sys.argv[1]))
