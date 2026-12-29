"""Compare the branch scorers with the independent reading of recorded decisions."""
import json
from pathlib import Path
import sys


def compare_scores(s, dirs):
    def equal(x, y):
        if not abs(x-y) <= 1e-11:
            raise ValueError(f'{x} vs {y}')

    def same(a,b):
        if isinstance(b, dict):
            b = [b['mean'],*b['ci95']] if 'ci95' in b else [b[k] for k in ('mean','low','high')]
        for v,w in zip((a['mean'],a['low'],a['high']),b,strict=True):
            equal(v,w)

    r,t,b = [s[key] for key in ('D-routing-11','D-temporal-11','B-depth-11')]
    route, time, depth = [json.loads((Path(d)/'results'/'summary.json').read_text()) for d in dirs]
    for k in ('primary','practical','passed','support','forecast','choice','transfer','checks',
              'outcomes','pairs','fresh_pairs'):
        assert r[k]==route[k],(k,r[k],route[k])
    def boot(a,b):
        same(a,b)
        for i,j in zip(a['series']+a['corrected'],b['by_series']+b['corrected'],strict=True):
            equal(i,j)
        equal(a['wins'],b['wins'])
    for k in ('P','Q','M'):
        for name in ('n','error','baseline_error'):
            equal(r['scores'][k][name],route['scores'][k][name])
        boot(r['scores'][k]['gain'],route['scores'][k]['gain'])
    for group in ('gains','fresh'):
        for k,g in r[group].items():
            boot(g,route[group][k])
    for key,counts in r['effects'].items():
        for k,v in counts.items():
            equal(v,route['effects'][key][k])
    for k,v in r['net'].items():
        equal(v,route['policies'][k]['net_pair'])
    for k in ('primary','transfer','null_ok','benefit','practical'):
        assert t[k]==time[k],k
    for w,cell in t['worlds'].items():
        other = time['worlds'][w]
        assert cell['passing']==other['passing']
        assert cell.get('checks')==other.get('checks')
        for k,rec in other['estimates'].items():
            for num,expected in rec.items():
                equal(cell['estimates'][k][num],expected)
    for k in ('primary','practical','checks','both'):
        assert b[k]==depth[k],k
    for k in ('drift','length'):
        same(b[k],depth[k])
    for w,group in depth['panels'].items():
        for term,stats in group.items():
            for k,rec in stats.items():
                same(b['panels'][w][term][k],rec)


if __name__ == '__main__':
    if len(sys.argv)!=4 or not __debug__:
        raise SystemExit('python3 compare_scores.py ROUTING TEMPORAL DEPTH')
    compare_scores(json.loads(Path(__file__).with_name('summary.json').read_text()), sys.argv[1:])
    print('All branch verdicts and specified comparisons match.')
