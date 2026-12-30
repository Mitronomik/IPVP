"""Descriptive decomposition of the Life-H15 B-depth acquisition decisions."""
from pathlib import Path
import json
import sys
import numpy as np


def data(path):
    with np.load(path,allow_pickle=False) as z:
        return dict(z)


def count(mask):
    return int(np.count_nonzero(mask))


def describe(life,root):
    test = data(life/'test.npz')
    out = data(root/'outcomes.npz')
    choices = data(root/'choices.npz')
    simple = data(root/'model.npz')['simple']
    table = []
    for j,p in enumerate((.1,1.,16.)):
        for k,h in enumerate((1,6)):
            act = choices['pick'][:, :, j, k]
            fallback = choices['alt'][:, :, k]
            fixed = int(simple[j,k])
            buy = act==2
            effective = out['blocked'][:,:,j,k]-out['net'][:,:,j,k]
            oracle = out['oracle'][:,:,j,k]
            gain = oracle[:,[1,4]]
            ambiguous = (gain.max(1)>1.e-10)&(gain.min(1)<-1.e-10)
            cs = dict(current=.8*test['current'][...,:h].mean(-1),
                      old=.2*test['old'][...,:h].mean(-1),
                      fees=test['mac'][...,:h].mean(-1)*5.e-10+5.e-6/h)
            cs['fees'][...,2] += 8.e-5*(p-1)
            np.testing.assert_allclose(sum(cs.values()),out['truth'][:,:,j,k],rtol=0,atol=1.e-13)
            entry = dict(price=p, horizon=h, simple=fixed, purchases=count(buy),
                         beneficial_vs_backup=count(buy & (effective > 1.e-10)),
                         beneficial_vs_all=count(buy & (oracle > 1.e-10)),
                         harm_vs_backup=count(buy & (effective < -1.e-10)),
                         harm_vs_all=count(buy & (oracle < -1.e-10)),
                         missed_vs_backup=count(~buy & ((out['blocked'][:,:,j,k]-
                                 out['truth'][:,:,j,k,2])>1.e-10)),
                         conflicting_111_pairs=count(ambiguous), fixed_comparison={}, backup_comparison={})
            for name, g in cs.items():
                def chosen(action):
                    return np.take_along_axis(g,action[...,None],axis=-1)[...,0]
                net = chosen(act)
                entry['fixed_comparison'][name] = float((g[...,fixed]-net).mean())
                entry['backup_comparison'][name] = float((chosen(fallback)-net).mean())
            table.append(entry)
    return dict(panels=table,overall={key:{col:float(np.mean([r[key][col] for r in table]))
                         for col in ('current','old','fees')}
                         for key in ('fixed_comparison','backup_comparison')})


if __name__=='__main__':
    print(json.dumps(describe(Path(sys.argv[1]),Path(sys.argv[2])),indent=2,allow_nan=False))
