"""Cross-check matched panels, keeping diagnostic and architectural data separate."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent


def collect(roots):
    design = json.loads((ROOT/'studies.json').read_text())
    studies = [json.loads((r/'results/summary.json').read_text()) for r in roots]
    support = json.loads((ROOT/'transfer/results/summary.json').read_text())
    paths = json.loads((roots[3]/'paths.json').read_text())
    gates,panels = {},{}
    for spec,study in zip(design,studies,strict=True):
        gates[spec['id']] = all(study[p]['primary'] and study[p]['practical'] for p in ('test','confirm'))
        assert study['passed']==gates[spec['id']]
    for name in ('test','confirm'):
        life,route,temporal,depth = [s[name] for s in studies]
        raw = roots[0]/'results'/(name+'.npz')
        assert hashlib.sha256(raw.read_bytes()).hexdigest()==temporal['input_sha256']
        with np.load(raw,allow_pickle=False) as d:
            q = d['check']
            assert q.shape==(128,12,8,12) and np.isin(q,[0,1,2]).all()
            assert d['sensor'].shape==(128,12,8)
            M = d['modes'].tolist()
            for i,k in enumerate(M):
                np.testing.assert_allclose(d['J'][...,i].mean(),life['J'][k])
                np.testing.assert_allclose(route['policy'][k]['J'],d['J'][...,i].mean((0,2)))
            ok = d['verdict']==d['fault'][...,None]
            success = ok[:,:,4:].all(2)
            combined = (success[:,2:6]&success[:,8:12]).mean((0,1))
            for k,v in temporal['joint'].items():
                np.testing.assert_allclose(v,combined[M.index(k)])
        aux = support[name]
        extra = paths[name]
        menu = extra['menu']
        assert extra['G_optimal']==extra['G_hits']+depth['missed']['n']
        assert menu['G_missed_unavailable']+menu['G_optimal_and_offered']==extra['G_optimal']
        panels[name] = dict(decisions=q.size,lines=128,
            primary={k:s[name]['primary'] for k,s in zip(gates,studies)},
            practical={k:s[name]['practical'] for k,s in zip(gates,studies)},
            cost=life['J'],brier=life['Brier'],accuracy=life['accuracy'],counts=route['counts'],
            joint=temporal['joint']['full'],chain_by_policy=temporal['joint'],
            depth_choices=depth['counts']['full'],depth_cost=depth['J'],V=depth['routes']['full'][3],
            growth_optimal=extra['G_optimal'],growth_available=menu['G_optimal_and_offered'],
            growth_unavailable=menu['G_missed_unavailable'],growth_hits=extra['G_hits'],
            transfer={k:aux[k] for k in ('accuracy','J','joint','history')})
    return dict(passed=all(gates.values()),studies=gates,supplement=support['passed'],cohorts=panels)


if __name__=='__main__':
    if len(sys.argv)!=5 or not __debug__:
        raise SystemExit('python3 -B collect.py LIFE ROUTING TEMPORAL DEPTH')
    print(json.dumps(collect([Path(p) for p in sys.argv[1:]]),indent=2,allow_nan=False))
