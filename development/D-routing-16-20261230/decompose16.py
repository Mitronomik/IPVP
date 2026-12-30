"""Descriptive decomposition after registration. No fitting or statistical tests."""
import json
from pathlib import Path
import sys
import numpy as np


def read(root,file):
    with np.load(root/file,allow_pickle=False) as record:
        return dict(record)


def describe(root):
    route = read(root,'requests.npz')['order'][0]
    actions = read(root,'actions.npz')
    act = actions['decision'][0]
    direct = actions['potential'][...,0]
    data = read(root,'costs.npz')
    loss = data['loss']
    i,j = np.indices(route.shape)
    y = np.take_along_axis(loss,actions['potential'][...,None],axis=-1)[...,0]
    actual = y[i,j,route]
    np.testing.assert_array_equal(actual,loss[i,j,route,act])
    benefit = y[...,0]-actual
    # Hold the decision fixed first, then hold the paid regime fixed.
    schedule = y[...,0]-loss[i,j,route,direct]
    change = loss[i,j,route,direct]-actual
    gains = {key:weight*(data[key][i,j,0,direct]-data[key][i,j,route,act])
             for key,weight in [('current',.8),('old',.2),('mac',5.e-10)]}
    np.testing.assert_allclose(schedule+change,benefit,rtol=0,atol=1.e-13)
    np.testing.assert_allclose(sum(gains.values()),benefit,rtol=0,atol=1.e-13)
    labels = ['D','A','T']
    tol = 1.e-8
    best = y.argmin(-1)
    margin = np.diff(np.sort(y,axis=-1)[...,:2],axis=-1)[...,0]
    winner = np.where(margin>tol,best,3)
    bad = winner==0
    excluded = y[...,0]+tol < loss[...,1:,:].min(axis=(-2,-1))
    assert np.all(excluded<=bad)
    def row(mask):
        def count(event):
            return int(np.sum(mask & event))
        def avg(value):
            return float(np.mean(value[mask])) if mask.any() else None
        return dict(n=int(mask.sum()),lines=int(mask.any(-1).sum()),
                    chosen=[count(route==k) for k in range(3)],
                    winner=[count(winner==k) for k in range(4)],
                    changed_to_g=count((act==1)&(direct==0)),
                    changed_to_f=count((act==0)&(direct==1)),
                    better_action=count(change>tol),worse_action=count(change < -tol),
                    total_better=count(benefit>tol),total_worse=count(benefit < -tol),
                    mean_gain=avg(benefit),regime_gain=avg(schedule),action_gain=avg(change),
                    components={key:avg(val) for key,val in gains.items()},
                    gain_vs_always=[avg(y[...,k]-actual) for k in range(3)])
    twins = {}
    seen = np.zeros_like(route,dtype=bool)
    for code,(a,b) in {'010':(1,6),'100':(2,7),'111':(5,4)}.items():
        np.testing.assert_array_equal(route[:,a],route[:,b])
        np.testing.assert_array_equal(direct[:,a],direct[:,b])
        seen[:,[a,b]] = True
        conflict = ((winner[:,a]!=winner[:,b])&(winner[:,a]<3)&(winner[:,b]<3))
        changed = act[:,a]!=act[:,b]
        twins[code] = dict(pairs=len(route),conflicts=int(conflict.sum()),
                           asked=[int(np.sum(route[:,a]==k)) for k in range(3)],
                           diverged=[int(np.sum(changed&(route[:,a]==k))) for k in range(3)])
    return dict(all=row(route>=0),paid=row(route>0),selected={k:row(route==l) for l,k in enumerate(labels)},
                both_worse=row(bad),even_best_paid_action_worse=row(excluded),
                twins=twins,paired_contexts=row(seen),unpaired_contexts=row(~seen))


if __name__=='__main__':
    if len(sys.argv)!=2 or not __debug__:
        raise SystemExit('python3 -B decompose16.py RESULTS')
    print(json.dumps(describe(Path(sys.argv[1])),indent=2,allow_nan=False))
