"""Post-readout timing diagnostics. No fitting and no modification of decisions."""
import json
from pathlib import Path
import sys
import numpy as np


def timing(d):
    row = d['modes'].tolist()
    full = row.index('full')
    used = d['route'][...,full]>=2
    consumed = used.cumsum(-1)
    budget = consumed-used<16
    all_spent = consumed[...,-1]==16
    t = np.arange(48)
    b = d['bounds'][:,1,None]
    before_b = (used&(t<b[...,None])).sum(2)==16
    end = (consumed==16).argmax(-1)[all_spent]
    output = dict(lives=int(used[...,0].size),spent=int(all_spent.sum()),
                  median_exhaustion_t=float(np.median(end)) if len(end) else None,
                  before_b=before_b.sum(0).tolist(),blocks=[])
    for start in range(0,48,12):
        sl = slice(start,start+12)
        cost = d['J'][:,:,sl,:]
        avg = {name:float(cost[...,row.index(name)].mean()) for name in ('full','clock','reverse')}
        output['blocks'].append(dict(start=start,purchases=int(used[:,:,sl].sum()),
                    opportunities=int(budget[:,:,sl].sum()),J=avg))
    assert sum(x['purchases'] for x in output['blocks'])==used.sum()
    return output


if __name__=='__main__':
    data = {}
    for panel in ('test','confirm'):
        with np.load(Path(sys.argv[1])/(panel+'.npz'),allow_pickle=False) as archive:
            data[panel] = timing(dict(archive))
    print(json.dumps(data,indent=2,allow_nan=False))
