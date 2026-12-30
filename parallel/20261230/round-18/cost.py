"""Descriptive decomposition after H18. Reuse the two panels, never refit."""
import argparse
import importlib.util
import json
from pathlib import Path
import numpy as np


def loss(a):
    return (.8*a[...,0]+.2*a[...,1]+5e-10*a[...,2]).mean(-1)


def analyze(d,charged):
    modes = d['modes'].tolist()
    actual = loss(d['ledger'])
    full,direct,fixed = (actual[:,modes.index(k)] for k in ('full','direct','fixed'))
    hold = loss(charged)
    parts = np.stack((full-direct,direct-hold,hold-fixed),axis=-1).mean(1)
    np.testing.assert_allclose(parts.sum(1),(full-fixed).mean(1),atol=1e-14)
    row = d['log'][:,0]
    eligible = row[:,:,2]<9
    paid = row[:,:,0]==2
    panel = loss(d['panel'])
    # Forecast quality for the actual paid action and zero-cost pre-probe recommendation.
    actual_action = row[:,:,1].astype(int)
    i,j = np.indices(paid.shape)
    chosen = panel[i,j,paid.astype(int),actual_action]
    np.testing.assert_array_equal(chosen,full)
    unprobed_F = panel[:,:,0,0]
    perfect_T = panel[:,:,1].min(-1)
    perfect_direct = panel[:,:,0].min(-1)
    best_paid = np.where(paid,perfect_T,full)
    matched_F = panel[i,j,paid.astype(int),0]
    growth = actual_action==1
    assert (growth<=eligible).all()
    return dict(mean_full=float(full.mean()),mean_charged_F=float(hold.mean()),
                mean_unmanaged_F=float(fixed.mean()),mean_difference=float((full-fixed).mean()),
                parts=dict(zip(('probe_policy','direct_growth','control_reserve'),parts.mean(0).tolist())),
                paid=int(paid.sum()),growth=int(growth.sum()),
                growth_good_same_payment=int((growth&(chosen<matched_F)).sum()),
                growth_good_vs_immediate_F=int((growth&(chosen<unprobed_F)).sum()),
                best_paid_beats_immediate_F=int((paid&(perfect_T<unprobed_F)).sum()),
                best_paid_beats_best_immediate=int((paid&(perfect_T<perfect_direct)).sum()),
                local_full_minus_F=float((full-unprobed_F).mean()),
                local_perfect_revision_minus_F=float((best_paid-unprobed_F).mean()),
                local_perfect_direct_minus_F=float((perfect_direct-unprobed_F).mean())),parts


def main(root,out):
    spec = importlib.util.spec_from_file_location('life18',root/'life18.py')
    life = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(life)
    out.mkdir(exist_ok=False)
    summary = {}
    for part in ('test','confirm'):
        d = np.load(root/'results'/(part+'.npz'),allow_pickle=False)
        ledger = np.empty((128,4,4,4))
        for i,ids in enumerate(d['seeds']):
            env = life.Env(tuple(map(int,ids)),True)
            net = env.start
            for t in range(4):
                net,_,ledger[i,t] = env.deploy(net,t,False,0,12000)
        summary[part],parts = analyze(d,ledger)
        np.savez_compressed(out/(part+'.npz'),seeds=d['seeds'],charged_F=ledger,parts=parts)
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('life',type=Path)
    parser.add_argument('out',type=Path)
    args = parser.parse_args()
    main(args.life.resolve(),args.out)
