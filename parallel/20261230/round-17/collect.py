"""Aggregate independent cohorts without pooling subsidiary analyses."""
from pathlib import Path
import json
import sys
import numpy as np


def collect(roots):
    def read(path):
        return json.loads(path.read_text())
    def score(family):
        return dict(passed=sum(r['passed'] for r in family.values()),required=len(family))
    studies = {}
    for key,root in zip(('Life-H17','D-routing-17','D-temporal-17','B-depth-17'),roots,strict=True):
        s = read(root/'results/summary.json')
        studies[key] = dict(primary=s['primary'],practical=s['practical'],
                            main=score(s['main']),controls=score(s['controls']))
    life = roots[0]
    cohorts = {}
    for name,file in [('test','summary'),('confirm','confirmation')]:
        s = read(life/'results'/(file+'.json'))
        with np.load(life/'results'/(name+'.npz'),allow_pickle=False) as d:
            log = d['log'][:,0]
            m = d['first'][:,2]
            f = d['first'][:,0,0]
        loss = (.8*m[...,0]+.2*m[...,1]+5.e-10*m[...,2]).mean(-1)
        is_trial = log[...,2]==2
        cohorts[name] = dict(n=len(log),fixed_loss=float((.8*f[...,0]+.2*f[...,1]+5.e-10*f[...,2]).mean()),total_trials=int(is_trial.sum()),
                             grew_on_trial=int(log[...,3][is_trial].sum()),
                             first_better_growth=int((loss[:,1]<loss[:,0]).sum()),
                             carry_percent=100*(1-s['paired_loss'][2]/s['paired_loss'][1]),
                             report=s)
    release = read(life/'results/eligibility.json')
    probe = read(life/'probe_cost/results/summary.json')
    return dict(studies=studies,cohorts=cohorts,release=release,probe_cost=probe)


if __name__=='__main__':
    print(json.dumps(collect(list(map(Path,sys.argv[1:]))),indent=2,allow_nan=False))
