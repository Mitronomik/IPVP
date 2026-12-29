"""Diagnostic controller costs, decision changes and noise comparisons. No fitting."""
from pathlib import Path
import csv
import json
import argparse
import numpy as np


def ci(z):
    x=np.array(z,dtype=float)
    m=float(x.mean())
    h=float(2.178813*np.std(x,ddof=1)/np.sqrt(len(x)))
    return [m,m-h,m+h]


def run(path):
    with (path/'windows.csv').open() as f:
        rows={(int(v['seed']),v['panel'],v['arm'],v['window']):float(v['net'])
              for v in csv.DictReader(f)}
    output={}
    for mode in ('switch','iid'):
        items=[]
        for seed in range(42001,42014):
            with np.load(path/f'line{seed}.npz',allow_pickle=False) as a:
                ids=a[mode+'_choices']
                start=a[('main' if mode=='switch' else 'independent')+'_cuts'][:,0]
            idx=start[:,None]+8+np.arange(8)
            loss=ids[np.arange(len(start))[:,None],idx,0]
            seq,once,masked=ids[...,0],ids[...,1],ids[...,2]
            # Charge a full 3-head controller and the conditional second call.
            extra=.01*(256+240*(seq>0))/288
            conservative_once=.01*256/288
            reduced_once=.01*240/288
            net=rows[seed,mode,'seq','all']
            once_reward=rows[seed,mode,'once','all']
            rule=rows[seed,mode,'threshold','all']
            items.append(dict(net=net,once=once_reward,threshold=rule,
                              seq_charged=net-extra.mean(),
                              vs_threshold=net-rule,
                              charged_vs_threshold=net-extra.mean()-rule,
                              charged_vs_once=net-extra.mean()-once_reward+conservative_once,
                              charged_vs_once_reduced=net-extra.mean()-once_reward+reduced_once,
                              chosen_different=np.mean(seq!=once),single_during_loss=np.mean(loss==0),
                              loss_vs_one=rows[seed,mode,'seq','loss']-rows[seed,mode,'k1','loss']))
        output[mode]={k:ci([v[k] for v in items]) for k in items[0]}
    return output


if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('results',type=Path)
    print(json.dumps(run(args.parse_args().results),indent=2,allow_nan=False))
