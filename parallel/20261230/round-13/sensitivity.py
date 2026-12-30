"""Descriptive checks added after viewing the results. No changes to the protocol."""
import csv
import json
from pathlib import Path
import sys
import numpy as np
from recheck import agree,read,tally

ROOT = Path(__file__).resolve().parent


def ties(folder, summary):
    with (folder/'lines.csv').open() as stream:
        lines = list(csv.DictReader(stream))
    out = []
    for world,tab in summary['estimates'].items():
        for key,row in tab.items():
            xs = [x for x in lines if x['world']==world]
            for x,y in zip(xs,row['paired'],strict=True):
                value = float(x[key])
                if np.sign(value)!=np.sign(y):
                    assert y==0 and abs(value)<2.e-16
                    out.append(dict(world=world,key=key,seed=int(x['seed']),archived=value,
                                    count_difference=0,archived_wins=sum(float(r[key])>0 for r in xs),
                                    actual_wins=row['positive']))
    return out


def price_and_tail(folder,summary):
    # Examine mean components with the original denominator and unchanged choices.
    x = []
    for s in (53100001,54100001,55100001):
        for i in range(0,48,8):
            z = read(folder/f'{s}_{i:02d}.npz')
            pairs = z['kind']==1
            act = z['decision'][pairs]
            e,c = [np.take_along_axis(z[k][pairs],act,axis=1).astype(float) for k in ('mse','cost')]
            x.append((e,c))
    err,search = (np.concatenate(a) for a in zip(*x))
    overhead = np.array([16090]*4+[15562,15259,14662,0,12288,12288,16090])
    out = {}
    for j,k in ((1,'noQ'),(2,'noM'),(4,'A'),(6,'V')):
        exact = err[:,j]-err[:,0]
        search_delta = (search[:,j]-search[:,0])*.003/1.e6
        fixed = (overhead[j]-overhead[0])*.003/1.e6
        total = exact+search_delta+fixed
        agree(total.mean(),summary['gains'][k]['mean'])
        # Same number of trajectories per series in the registered analysis.
        # Delete one trajectory at a time, keeping equal series weights.
        series = total.reshape(3,48,96).mean(2)
        loo = total.mean()+(series.mean(1,keepdims=True)-series)/(3*47)
        big = np.abs(exact)>.1
        tail = exact[big].sum()/len(total)
        out[k] = dict(mse_gain=exact.mean(),search_saved=search_delta.mean(),fixed_saved=fixed,
                      gain=total.mean(),large_avoided=tally(exact>.1),large_added=tally(exact<-.1),
                      large_mse_contribution=tail,remaining_mse_gain=exact.mean()-tail,
                      min_omit_one=loo.min(),max_omit_one=loo.max())
    return out


def split_decisions(folder,summary):
    # A decision that salvages value vs the other channel can still lose money vs abstention.
    benefits,choices = [],[]
    for seed in range(53001,53014):
        z = read(folder/f'lock{seed}.npz')
        raw = read(folder/f'line{seed}.npz')['totals']
        costs = raw.mean(axis=2)[...,:3].sum(-1)
        v = -(costs[...,:1]+costs[...,1:])/np.array([256,4224])
        a = np.where(z['a']==1,v[:,:,1],v[:,:,0])
        benefits.append(v[:,:,2:4]-a[:,:,None])
        choices.append(z['buy'][:,:,:2])
    gain,pick = np.stack(benefits),np.stack(choices)
    diff = pick[:,:,:,0]!=pick[:,:,:,1]
    sel = (pick*gain).sum(axis=3)[diff]
    other = ((~pick)*gain).sum(axis=3)[diff]
    better = sel>other
    agree(sel.size,summary['differing_pairs'])
    agree((sel-other).sum()/(4*diff.size),summary['families']['probes']['matched']['mean'])
    return dict(pairs=diff.size,different=sel.size,relative_win=tally(better),
                relative_win_profitable=tally(better&(sel>0)),
                relative_win_negative=tally(better&(sel<0)),relative_tie=tally(sel==other),
                switched_net=sel.sum(),rejected_net=other.sum())


def describe(dirs,results):
    r,t,d = [Path(p)/'results' for p in dirs]
    return dict(temporal_ties=ties(t,results['D-temporal-13']),
                routing=price_and_tail(r,results['D-routing-13']),
                purchases=split_decisions(d,results['B-depth-13']))


if __name__=='__main__':
    if len(sys.argv)!=4 or not __debug__:
        raise SystemExit('python3 -B sensitivity.py ROUTING TEMPORAL DEPTH')
    output = describe(sys.argv[1:],json.loads((ROOT/'summary.json').read_text()))
    print(json.dumps(output,indent=2,allow_nan=False))
