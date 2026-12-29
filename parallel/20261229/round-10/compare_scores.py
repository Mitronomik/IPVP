"""Compare the branch scorers with the independent reading of recorded decisions."""
import json
from pathlib import Path
import sys


def compare_scores(s, dirs):
    def equal(x, y):
        if not abs(x-y) <= 1e-10:
            raise ValueError(f'{x} vs {y}')

    def same(a,b):
        if isinstance(b, dict):
            b = [b['mean'],*b['ci95']] if 'ci95' in b else [b[k] for k in ('mean','low','high')]
        for v,w in zip((a['mean'],a['low'],a['high']),b,strict=True):
            equal(v,w)

    r,t,b = [s[key] for key in ('D-routing-10','D-temporal-10','B-depth-10')]
    route, time, depth = [json.loads((Path(d)/'results'/'summary.json').read_text()) for d in dirs]
    for k in ('primary','doubling','passed','local','confirmed','timing','sufficient','practical',
              'full','fresh_positive'):
        assert r[k]==route[k],k
    p = route['panels'][1]
    for k in ('pairs','fresh_pairs','different','effective'):
        equal(r[k],p[k])
    for key,record in r['methods'].items():
        for k,g in record['gains'].items():
            same(g,p[key]['gains'][k])
            for a,x in zip(g['series'],p[key]['gains'][k]['by_series'],strict=True):
                equal(a,x)
        for k,x in record['effects'].items():
            equal(x,p[key]['effects'][k])
    for key,g in r['fresh'].items():
        same(g,p['fresh'][key])
    for k,v in r['net'].items():
        equal(v,p['policies'][k]['net_pair'])
    for k in ('primary','transfer','null_ok','checks'):
        assert t[k]==time[k],k
    for world,schedules in t['cells'].items():
        same(t['shortening'][world],time['shortening'][world])
        for mode,cell in schedules.items():
            ref = time['cells'][world][mode]
            for k,val in ref['estimates'].items():
                same(cell['estimates'][k],val)
            equal(cell['passing'],ref['passing'])
            if world=='null':
                assert cell['warning']==ref['warning']
    for k in ('calibration','primary','practical','checks'):
        assert b[k]==depth[k],k
    for panel,prices in b['panels'].items():
        for price,cell in prices.items():
            ref = depth['panels'][panel][price]
            for k in ('wins','different'):
                equal(cell[k],ref[k])
            for k,val in ref['estimates'].items():
                same(cell['estimates'][k],val)


if __name__ == '__main__':
    if len(sys.argv)!=4 or not __debug__:
        raise SystemExit('python3 compare_scores.py ROUTING TEMPORAL DEPTH')
    compare_scores(json.loads(Path(__file__).with_name('summary.json').read_text()), sys.argv[1:])
    print('All branch verdicts and specified comparisons match.')
