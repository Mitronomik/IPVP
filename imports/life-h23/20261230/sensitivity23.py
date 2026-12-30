"""Post-primary matched substitutions for the extra history alone, at fixed base inputs."""
from itertools import permutations
import json
from pathlib import Path
import sys
import numpy as np
from replay23 import gate,load

GROUPS = {'diagnosis':[1,2],'error':[3],'action_change':[5]}


def decompose(values):
    # Average the incremental differences over all six possible group orders.
    parts = np.zeros((*values.shape[:-1],3))
    for order in permutations(range(3)):
        before = 0
        for i in order:
            after = before|(1<<i)
            parts[...,i] += (values[...,after]-values[...,before])/6.
            before = after
    np.testing.assert_allclose(parts.sum(-1),values[...,7]-values[...,0],rtol=0,atol=1.e-14)
    return parts


def analyze(p,m):
    hist = p['history']
    np.testing.assert_array_equal(hist[:,0,:,[0,4,6]],hist[:,1,:,[0,4,6]])
    np.testing.assert_array_equal(hist[:,0,:6],hist[:,1,:6])
    values = []
    for mask in range(8):
        altered = hist[:,0].copy()
        for bit,group in enumerate(GROUPS.values()):
            if (mask>>bit)&1:
                altered[...,group] = hist[:,1][...,group]
        x = np.broadcast_to(altered[:,None],hist.shape)
        z = gate(m,p['base'],x).mean(-1)
        values.append(((z>m['cut'])&(p['tokens']>0)).astype(float))
    data = np.stack(values,axis=-1)
    np.testing.assert_array_equal(data[...,0],p['buy'][:,:,0,0])
    np.testing.assert_array_equal(data[...,7],p['buy'][:,:,1,0])
    per_line = data.mean(1)
    parts = decompose(per_line)
    return dict(purchases=data.astype(int).sum((0,1)).tolist(),
                contribution_pp=dict(zip(GROUPS,(100*parts.mean(0)).tolist())),
                total_pp=float((per_line[:,7]-per_line[:,0]).mean()*100),
                line_contributions=parts.tolist())


def report(root):
    m = load(root/'models.npz')
    return {part:analyze(load(root/(part+'-probe.npz')),m) for part in ('test','confirm')}


if __name__=='__main__':
    if len(sys.argv)!=2 or not __debug__:
        raise SystemExit('python3 -B sensitivity23.py RESULTS')
    print(json.dumps(report(Path(sys.argv[1])),indent=2,allow_nan=False))
