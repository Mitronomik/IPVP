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

    r,t,b = [s[key] for key in ('D-routing-07','D-temporal-07','B-depth-07')]
    route, time, depth = [json.loads((Path(d)/'results'/'summary.json').read_text()) for d in dirs]
    for k in ('timing','practical','contribution','discrimination','passed'):
        equal(r[k],route[k])
    p = route['panels'][1]
    for k,rec in r['gain'].items():
        same(rec,p['gains'][k])
    for k,rec in r['delta_brier'].items():
        same(rec,route['scores']['gains'][k])
    for k,rec in r['brier'].items():
        equal(rec,route['scores']['brier'][k])
    same(r['feasible_at_budget'],p['bounds']['fixed_budget']['gain_vs_V'])
    equal(r['changed_windows'],route['scores']['changed_windows'])
    for k in ('switched','movable','moved_effective'):
        equal(r['choices'][k],p['effects'][k])
    for key,stats in t['estimates'].items():
        world,mode,net = key.split('_')
        expected = time[world][mode][net]
        for k,rec in stats.items():
            if k!='next16':
                same(rec,expected['estimates'][k])
        if world=='clean' and mode=='change':
            for k in ('passing','passed'):
                equal(t['checks'][net][k],expected[k])
        if world=='null':
            equal(t['warnings'][mode+'_'+net],expected['warning'])
    equal(b['primary'],depth['primary'])
    assert b['checks']==depth['checks']
    for key in ('base','new','held'):
        actual, expected = b['panels'][key], depth['panels'][key]
        equal(actual['passing'],expected['passing'])
        equal(actual['primary'],expected['preserved'])
        for k in ('mask_gain','less_excess','mse_change','direct_mask_gain','vs_old','charged_vs_rule',
                  'vs_teacher','vs_blind','vs_direct_masked','vs_random','vs_force_first','vs_force_second',
                  'charged_vs_teacher','vs_O','mac_ratio','mask_gain_low','mask_gain_mid','mask_gain_high'):
            same(actual['estimates'][k],expected['estimates'][k])


if __name__ == '__main__':
    if len(sys.argv)!=4 or not __debug__:
        raise SystemExit('python3 compare_scores.py ROUTING TEMPORAL DEPTH')
    compare_scores(json.loads(Path(__file__).with_name('summary.json').read_text()), sys.argv[1:])
    print('All branch verdicts and specified comparisons match.')
