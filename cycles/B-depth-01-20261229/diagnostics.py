"""Exploratory post-hoc controls. No influence on the registered decisions."""
from pathlib import Path
import json
from itertools import product
import math
import argparse
import numpy as np
from depth import SEEDS, MODES, K, PRICE, interval


def analytic_gate(x):
    # Given the size of each local evidence, integrate over its missing direction.
    # This rule knows the nominal observation model, even on the noise panel.
    mag=np.abs(x[:,4:8]).astype(float)*math.log(4)
    prob=1/(1+np.exp(-mag))
    risks=[]
    for k in K:
        signs=np.array(list(product((-1,1),repeat=int(k))))
        mass=np.where(signs[None,:,:]>0,prob[:,None,:k],1-prob[:,None,:k]).prod(-1)
        np.testing.assert_allclose(mass.sum(1),1)
        p=1/(1+np.exp(-(mag[:,:k]@signs.T)))
        risks.append((mass*p*(1-p)).sum(1))
    return (np.column_stack(risks)+PRICE*K).argmin(1)


def inspect(a,mode):
    x,p,y=[a[mode+'_'+k] for k in ('x','p','y')]
    policy=a[mode+'_pick']
    rewards=.25-(p.astype(float)-y[:,None])**2-PRICE*K
    analytic=analytic_gate(x)
    ix=np.arange(len(y))
    net=rewards[ix,policy].mean()
    fixed=int(a['calibration'][0])
    confidence=a[mode+'_simple']
    extra=PRICE*(9*16+16*2)/(4*9*8)
    return dict(analytic_depth=K[analytic].mean(),analytic_net=rewards[ix,analytic].mean(),
                vs_analytic=net-rewards[ix,analytic].mean(),
                fixed_with_gate_charge=net-extra-rewards[:,fixed].mean(),
                confidence_with_gate_charge=net-extra-rewards[ix,confidence].mean(),
                confidence_depth=K[confidence].mean())


def report(path):
    summary={}
    for mode in MODES:
        obs=[]
        for seed in SEEDS:
            with np.load(path/f'line{seed}.npz',allow_pickle=False) as a:
                obs.append(inspect(a,mode))
        summary[mode]={k:interval(np.array([o[k] for o in obs])) for k in obs[0]}
    return summary


if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('results',type=Path)
    print(json.dumps(report(args.parse_args().results),allow_nan=False,indent=2))
