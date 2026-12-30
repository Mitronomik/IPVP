"""Cross-check primary and exploratory results, keeping the six pilot lines separate."""
from pathlib import Path
import json
import sys
import numpy as np
from cost import analyze

HERE = Path(__file__).resolve().parent


def read(folder):
    return json.loads((folder/'results'/'summary.json').read_text())


def collect(roots):
    life,route,time,depth,pilot = map(read,roots)
    passed = {k:s['passed'] for k,s in zip(('life','routing','temporal','depth'),(life,route,time,depth))}
    out = dict(passed=all(passed.values()),studies=passed,pilot=pilot['loss'],cohorts={})
    for key in ('test','confirm'):
        a,b,c,d = [s[key] for s in (life,route,time,depth)]
        with np.load(roots[0]/'results'/(key+'.npz'),allow_pickle=False) as data, np.load(
                HERE/'cost-results'/(key+'.npz'),allow_pickle=False) as priced:
            np.testing.assert_array_equal(priced['seeds'],data['seeds'])
            hold = priced['charged_F']
            n = data['log'][:,5,:,2,None]
            unit = 1200*n*(n+6)
            fee = np.array([12000,0,0,0])
            steps = (810000-fee)//unit
            np.testing.assert_array_equal(hold[...,3],steps)
            np.testing.assert_array_equal(hold[...,2],fee+steps*unit)
            cost,parts = analyze(data,hold)
            np.testing.assert_array_equal(priced['parts'],parts)
            if cost!=json.loads((HERE/'cost-results/summary.json').read_text())[key]:
                raise ValueError('Additional analysis differs')
            if cost['paid']!=b['counts']['paid']['events'] or b['counts']['available']['events']!=d['horizons']['full']['eligible']:
                raise ValueError('Exposure mismatch')
            routes = data['local_action']
            local = data['local']
            losses = (.8*local[...,0]+.2*local[...,1]+5e-10*local[...,2]).mean(-1)
            growth = routes[...,0,1]!=routes[...,1,1]
            mask_detail = dict(
                growth_changed=int(growth.sum()),
                worse_with_change=int((growth&(losses[...,1]>losses[...,0])).sum()),
                better_with_change=int((growth&(losses[...,1]<losses[...,0])).sum()),
                extra_paid_F=int(((routes==[[0,0],[2,0]]).all(axis=(-1,-2))).sum()),
                direct_instead_of_paid_G=int(((routes==[[2,1],[1,1]]).all(axis=(-1,-2))).sum()))
            if c['opportunity']['valid']['events']!=data['local_valid'].sum():
                raise ValueError('Local interventions differ')
        out['cohorts'][key] = dict(life=a,routing=dict(counts=b['counts'],decisions=b['decisions']),
                temporal=dict(mask_detail=mask_detail,changed=c['changed'],mask=c['main']['mask']),depth=d['horizons'],cost=cost)
    return out


if __name__=='__main__':
    print(json.dumps(collect(list(map(Path,sys.argv[1:]))),indent=2,allow_nan=False))
