"""Reconcile all H23 studies at the line level and check the ancillary decomposition."""
import csv
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent


def read(p):
    return json.loads(p.read_text())


def collect(roots):
    sys.path.insert(0,str(roots[0]))
    from sensitivity23 import report
    sensitivity = report(roots[0]/'results')
    assert sensitivity==read(roots[0]/'sensitivity.json')
    reports = [read(root/'results/summary.json') for root in roots]
    shift = read(ROOT/'shift/summary.json')
    names = [s['id'] for s in read(ROOT/'studies.json')]
    with (roots[3]/'choices.csv').open() as f:
        choices = list(csv.DictReader(f))
    panels,cohorts = {},{}
    for panel in ('test','confirm'):
        life,route,time,depth = [s[panel] for s in reports]
        with np.load(roots[0]/('results/'+panel+'.npz')) as file:
            d = dict(file)
        with np.load(ROOT/'shift'/(panel+'.npz')) as file:
            assert not set(map(tuple,d['seeds'])).intersection(map(tuple,file['seeds']))
        panels[panel] = {n:{k:rep[panel][k] for k in ('primary','practical')}
                        for n,rep in zip(names,reports,strict=True)}
        for j,k in enumerate(d['modes']):
            pay = d['route'][...,j]>=2
            assert np.max(pay.sum(2))<=16
            np.testing.assert_allclose(d['J'][...,j].mean(),life['J'][k],rtol=0,atol=2.e-15)
            np.testing.assert_allclose(route['policy'][k]['J'],life['means'][k],rtol=0,atol=2.e-15)
            np.testing.assert_array_equal(pay.sum((0,2)),route['policy'][k]['spent'])
        growth = [row for row in choices if row['panel']==panel and row['full']=='G']
        count = [sum(int(v['future_steps'])==j for v in growth) for j in (0,1,2)]
        assert sum(count)==len(growth)==depth['growth']['chosen']
        assert depth['rollback']['chosen']==depth['counts']['full'][3]
        np.testing.assert_allclose(life['tests']['feedback']['mean']*100,sensitivity[panel]['total_pp'])
        cohorts[panel] = dict(lines=len(d['seeds']),decisions=int(d['route'].size),
            J=life['J'],main={k:v[0] for k,v in life['means'].items()},seed_wins=life['seed_wins'],
            paid_full=life['purchases']['full'],paid_h22=life['purchases']['h22'],
            switched=life['swapped'],eligible=life['available'],sensitivity=sensitivity[panel]['contribution_pp'],
            terminal={k:v['terminal']['joint'] for k,v in route['policy'].items()},
            changes=time['segments'],response={k:time['policies']['full'][k]['response'] for k in ('drop','recovery')},
            retention={k:time['policies'][k]['useful_rate'] for k in ('full','h22','nohistory','calibrated')},
            depth_J=depth['J'],depth_rmse=depth['rmse'],growth=depth['growth'],future_steps=count,
            rollback=depth['rollback'],damage=depth['challenge']['harm']['n'],sustained=depth['coverage']['sustained'],
            shift_response=shift[panel]['reaction']['full'],weaker=shift[panel]['weaker'])
    studies = {k:all(row[k]['practical'] for row in panels.values()) for k in names}
    assert list(studies.values())==[r['passed'] for r in reports]
    return dict(passed=all(studies.values()),studies=studies,panels=panels,cohorts=cohorts,
                supplement_transfer=shift['passed'])


if __name__=='__main__':
    if len(sys.argv)!=5 or not __debug__:
        raise SystemExit('python3 -B collect.py LIFE ROUTING TEMPORAL DEPTH')
    print(json.dumps(collect(list(map(Path,sys.argv[1:]))),indent=2,allow_nan=False))
