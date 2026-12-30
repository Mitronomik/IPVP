"""Descriptive decomposition after the declared tests, using paid outcomes only."""
from pathlib import Path
import csv
import json
import sys
import numpy as np


def data(root,out):
    with np.load(out/'orders.npz',allow_pickle=False) as z:
        ask = z['stage'][:,:,0].astype(bool)
        scores = z['scores'][:,:,0]
    with np.load(out/'decisions.npz',allow_pickle=False) as z:
        actions = z['action']
        equal,always = actions[:,:,5],actions[:,:,6]
    with np.load(root/'test.npz',allow_pickle=False) as z:
        ids = z['seeds']
        y = (.8*z['current']+.2*z['old']+z['mac']*5.e-10).mean(-1)[:,:,[0,2]]
        fees = z['fees'][:,:,2]
    i,j = np.indices(ask.shape)
    actual = actions[:,:,0]
    np.testing.assert_array_equal(actual,np.where(ask,always,equal))
    best = y.argmin(-1)
    stage = ask.astype(int)
    paid_best = best[i,j,stage]
    direct = y[i,j,0,equal]
    keep = y[i,j,1,equal]
    measured = y[i,j,1,always]
    loss = y[i,j,stage,actual]
    gain = direct-measured
    report = json.loads((out/'summary.json').read_text())
    np.testing.assert_allclose((direct-loss).mean(),report['controls']['direct']['mean'],rtol=0,atol=1.e-12)
    np.testing.assert_allclose((direct-keep)+(keep-measured),gain,rtol=0,atol=1.e-12)
    labels = report['scenarios']
    fields = ['source','line','stream','history','forecast','asked','trial_mac','direct','after_trial','final',
              'best_direct','best_paid','loss_direct','loss_after_trial','loss_final','gain_if_requested']
    records = []
    for r,(seed,line,stream) in enumerate(ids):
        for c,label in enumerate(labels):
            records.append([seed,line,stream,label,scores[r,c],stage[r,c],fees[r,c],equal[r,c],always[r,c],
                            actual[r,c],best[r,c,0],best[r,c,1],direct[r,c],measured[r,c],loss[r,c],gain[r,c]])
    def count(value):
        return int(np.count_nonzero(value))
    def section(columns):
        mask = np.zeros_like(ask)
        mask[:,columns] = 1
        selected = ask&mask
        return dict(n=count(mask),asked=count(selected),beneficial=count(mask&(gain>1.e-5)),
                    harmful=count(mask&(gain< -1.e-5)),used_benefit=count(selected&(gain>1.e-5)),
                    used_harm=count(selected&(gain< -1.e-5)),addressed=count(selected&(always!=equal)),
                    corrected=count(selected&(equal!=best[...,1])&(always==best[...,1])),
                    damaged=count(selected&(equal==best[...,1])&(always!=best[...,1])),
                    correct_direct=count(mask&(equal==best[...,0])),correct_after=count(mask&(actual==paid_best)),
                    growth=count(mask&(actual==1)),paid_growth=count(selected&(always==1)),
                    expense_contribution=(direct[selected]-keep[selected]).sum()/count(mask),
                    decision_contribution=(keep[selected]-measured[selected]).sum()/count(mask),
                    net=(direct[mask]-loss[mask]).mean())
    def pair(a,b):
        assert np.all(ask[:,a]==ask[:,b])
        same = ask[:,a]
        different = best[:,a,1]!=best[:,b,1]
        both = (always[:,a]==best[:,a,1])&(always[:,b]==best[:,b,1])
        return dict(paid_different_best=count(different),orders=count(same),different_when_ordered=count(different&same),
                    both_chosen_on_different=count(different&same&both),
                    both_if_forced_on_different=count(different&both),
                    changes=count(same&(actual[:,a]!=actual[:,b])))
    summary = dict(all=section(list(range(8))),timing=section([1,2,6,7]),twins=section([4,5]),
                   contexts={name:section([k]) for k,name in enumerate(labels)},
                   twin_pairs={labels[i].split('-')[0]:pair(i,j) for i,j in [(4,5),(1,6),(2,7)]})
    summary['timing_request_disagreements'] = int((ask[:,1]!=ask[:,2]).sum())
    return fields,records,summary


if __name__=='__main__':
    if len(sys.argv)!=4:
        raise SystemExit('python3 -B diagnostic16.py LIFE_RESULTS RESULTS NEW_DIRECTORY')
    root,out,dest = map(Path,sys.argv[1:])
    fields,records,summary = data(root,out)
    dest.mkdir(exist_ok=False)
    (dest/'diagnostic.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    with (dest/'cases.csv').open('x',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(fields)
        writer.writerows(records)
