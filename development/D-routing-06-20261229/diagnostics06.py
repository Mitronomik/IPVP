"""Descriptive decomposition after registration. No effect on pre-registered decisions."""
from pathlib import Path
import argparse
from collections import defaultdict
import json
import numpy as np


def describe(folder):
    columns = ('kind', 'decision', 'candidate', 'mse', 'cost')
    data = defaultdict(list)
    for path in sorted(folder.glob('8*_*.npz')):
        with np.load(path,allow_pickle=False) as z:
            for name in columns:
                data[name].append(z[name])
    kind, actions, candidate, mse, cost = (np.concatenate(data[k]) for k in columns)
    n = len(kind)
    assert n == 168 and (kind == 1).sum() == n*96
    pair = kind == 1
    picks = actions[pair][:,1]
    sel, cal, base = picks[:,0], picks[:,1], picks[:,2]
    alt = candidate[pair][:,1]
    triplets = cost[pair]
    err = mse[pair]
    ix = np.arange(len(sel))
    trajectory = ix//96
    switch = sel != base
    delta = triplets[ix,alt] - triplets[ix,base]
    change = err[ix,base] - err[ix,alt]
    realized = switch*change
    fee = switch*delta*.003/1.e6
    groups = defaultdict(list)
    for i in ix:
        groups[trajectory[i],base[i],alt[i],delta[i]].append(i)
    opportunity = np.zeros(len(sel),bool)
    movable = np.zeros(len(sel),bool)
    shuffled = np.zeros(len(sel))
    upper = np.zeros(len(sel))
    for ids in groups.values():
        m = int(switch[ids].sum())
        if 0 < m < len(ids):
            movable[ids] = True
            if np.ptp(change[ids]) > 1e-10:
                opportunity[ids] = True
        shuffled[ids] = change[ids].mean()*m/len(ids)
        upper[ids] = np.sort(change[ids])[::-1][:m].sum()/len(ids)
    extra = .003*400/1.e6
    price = -fee-extra
    def totals(mask):
        return dict(n=int(mask.sum()), improved=int((realized[mask] > 1e-10).sum()),
                    harmed=int((realized[mask] < -1e-10).sum()),
                    contribution_mse=realized[mask].sum()/len(sel),
                    contribution_fee=price[mask].sum()/len(sel),
                    contribution_net=(realized[mask]+price[mask]).sum()/len(sel))

    def influence(delta):
        means = delta.reshape(n,-1).mean(1)
        leave = (means.sum()-means)/(n-1)
        return dict(mean=means.mean(), positives=int((means > 1e-12).sum()),
                    negatives=int((means < -1e-12).sum()),
                    negligible=int((np.abs(means) <= 1e-12).sum()),
                    min_loo=leave.min(), max_loo=leave.max(),
                    series_means=means.reshape(3,-1).mean(1).tolist())

    loss = np.take_along_axis(err, picks[:,:4], axis=1)
    loss += .003*(np.take_along_axis(triplets, picks[:,:4], axis=1)
                  + np.array([15062,15062,14662,14860]))/1.e6
    np.testing.assert_allclose(loss[:,2]-loss[:,0],realized+price,atol=1.e-14)
    summary = json.loads((folder/'summary.json').read_text())['panels'][1]
    assert abs((realized-shuffled).mean()-summary['gains']['permutation']['mean']) < 1e-13
    assert abs((upper+price).mean()-summary['bounds']['fixed_budget']['gain_vs_V']['mean']) < 1e-13
    return dict(status='exploratory', movable_switch=totals(switch & movable),
                locked_switch=totals(switch & ~movable), no_switch=totals(~switch),
                switch_in_variable_groups=totals(switch & opportunity),
                trajectories_in_variable_groups=int(len(set(trajectory[opportunity]))),
                variable_windows=int(opportunity.sum()),
                vs_C=influence(loss[:,1]-loss[:,0]), vs_V=influence(realized+price),
                vs_D=influence(loss[:,3]-loss[:,0]), vs_permutation=influence(realized-shuffled),
                optimal_vs_permutation=influence(upper-shuffled),
                disagreement_with_C=int((sel!=cal).sum()),
                changes_error_vs_C=int((abs(err[ix,sel]-err[ix,cal])>1e-10).sum()))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('--write',action='store_true')
    args = p.parse_args()
    text = json.dumps(describe(args.folder),indent=2,allow_nan=False)+'\n'
    path = args.folder.parent / 'diagnostics.json'
    if args.write:
        with path.open('x') as out:
            out.write(text)
    if path.read_text()!=text:
        raise ValueError('Diagnostics mismatch')
    print('Descriptive decomposition checked')
