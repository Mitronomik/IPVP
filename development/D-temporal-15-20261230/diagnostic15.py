"""Descriptive cross-tabs, computed after the registered analysis."""
import json
from pathlib import Path
import sys
import numpy as np


def tabs(src):
    with np.load(Path(src)/'decisions.npz',allow_pickle=False) as f:
        d = dict(f)
    result = {}
    for name,options in (('pair',[1,3]),('all',[0,1,2,3])):
        cost = d['cost'][:,:,options]
        best = np.asarray(options)[cost.argmin(-1)]
        choices = d[name][:,:,0]
        cross = [[int(((best==i)&(choices==j)).sum()) for j in options] for i in options]
        tab = dict(options=options,rows_best_cols_recommended=cross,
                   ties=int(((cost==cost.min(-1,keepdims=True)).sum(-1)>1).sum()),
                   best=np.bincount(best.ravel(),minlength=4).tolist(),
                   matches=int((best==choices).sum()),gap=float(
                       (np.take_along_axis(d['cost'],choices[...,None],-1)[...,0]-cost.min(-1)).mean()),
                   correct_by_member=(d[name+'_members'][:,0]==best).sum((1,2)).tolist(),
                   distinct_from_unordered=int((choices!=d[name][:,:,2]).sum()))
        result[name] = tab
    return result


if __name__=='__main__':
    print(json.dumps(tabs(sys.argv[1]),indent=2,allow_nan=False))
