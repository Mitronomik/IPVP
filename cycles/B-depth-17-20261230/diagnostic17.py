"""Descriptive decomposition after the protocol. No changes to the decision rules."""
from pathlib import Path
import json
import sys
import numpy as np


def describe(path):
    with np.load(path,allow_pickle=False) as z:
        a = z['first']
        n = z['log'][:,0,0,0].astype(int)
        direct = z['log'][:,6,0,3]
        trial = z['log'][:,0,0,3]
    assert a.shape==(128,3,2,4,4) and np.isfinite(a).all()
    loss = (.8*a[...,0]+.2*a[...,1]+5.e-10*a[...,2]).mean(-1)
    def pair(control,treatment):
        v = control-treatment
        return dict(control=control.mean(),treatment=treatment.mean(),gain=v.mean(),
                    better=int((v>0).sum()),worse=int((v<0).sum()))
    result = dict(direct_G=int(direct.sum()),trial_G=int(trial.sum()),
                  fixed_F=pair(loss[:,0,0],loss[:,2,0]),
                  fixed_G=pair(loss[:,0,1],loss[:,2,1]),
                  direct_F_to_G=pair(loss[:,0,0],loss[:,0,1]),
                  inherited_F_to_G=pair(loss[:,2,0],loss[:,2,1]))
    for width in (3,6):
        group = a[n==width,...,3]
        assert np.all(group==group[0])
        result[f'work_steps_width{width}'] = group[0].astype(int).tolist()
    return result


if __name__=='__main__':
    root = Path(sys.argv[1])
    print(json.dumps({part:describe(root/(part+'.npz')) for part in ('test','confirm')},
                     indent=2,allow_nan=False))
