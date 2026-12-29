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

    r,t,b = [s[key] for key in ('D-routing-08','D-temporal-08','B-depth-08')]
    route, time, depth = [json.loads((Path(d)/'results'/'summary.json').read_text()) for d in dirs]
    for k in ('timing','practical','refusal','prediction','passed'):
        equal(r[k],route[k])
    p = route['panels'][1]
    for k,rec in r['gain'].items():
        if k not in ('without_choice_fee','mse_gain_vs_H'):
            same(rec,p['gains'][k])
    for k,data in r['scores'].items():
        same(data['gain'],route['scores'][k]['gain'])
        for name in ('n','error','baseline_error'):
            equal(data[name],route['scores'][k][name])
    same(r['feasible_at_budget'],p['bounds']['fixed_budget']['gain_vs_V'])
    for k in ('switched','movable','moved_effective','H_switched','vetoed','vetoed_effective'):
        equal(r['choices'][k],p['effects'][k])
    for key,stats in t['estimates'].items():
        world,mode,net = key.split('_')
        expected = time[world][mode][net]
        for k,rec in stats.items():
            if k!='next16':
                same(rec,expected['estimates'][k])
        if world=='matched' and mode=='change':
            for k in ('passing','passed'):
                equal(t['checks'][net][k],expected[k])
        if world=='null':
            equal(t['warnings'][mode+'_'+net],expected['warning'])
    for k in ('primary','beats_low'):
        equal(t[k],time[k])
    equal(t['replication'],time['cross']['passed'])
    for k,rec in t['cross'].items():
        same(rec,time['cross']['estimates'][k])
    if (Path(dirs[1])/'rule.json').exists():
        check_rule(t,Path(dirs[1]))
    equal(b['weighting'],depth['weighting'])
    equal(b['primary'],depth['primary'])
    assert b['checks']==depth['checks']
    for key in ('base','new','held'):
        actual, expected = b['panels'][key], depth['panels'][key]
        equal(actual['passing'],expected['passing'])
        equal(actual['primary'],expected['preserved'])
        for k in ('weighted_gain','less_excess','mse_change','vs_flat','charged_vs_rule',
                  'vs_teacher','vs_blind','vs_direct','vs_random','vs_force_first','vs_force_second',
                  'charged_vs_teacher','vs_O','mac_ratio','weighted_gain_low','weighted_gain_mid','weighted_gain_high'):
            same(actual['estimates'][k],expected['estimates'][k])


    return True


def check_rule(t, folder):
    import numpy as np
    from recheck import temporal
    with np.load(folder/'rule.npz',allow_pickle=False) as archive:
        post = temporal(folder/'results',archive)['posthoc']
    original = json.loads((folder/'rule.json').read_text())['estimates']
    for name,est in t['posthoc'].items():
        world,mode = name.split('_')
        for k,r in est.items():
            for field,value in r.items():
                assert abs(post[name][k][field]-value) < 1e-10
                assert abs(original[world][mode][k][field]-value) < 1e-10


if __name__ == '__main__':
    if len(sys.argv)!=4 or not __debug__:
        raise SystemExit('python3 compare_scores.py ROUTING TEMPORAL DEPTH')
    compare_scores(json.loads(Path(__file__).with_name('summary.json').read_text()), sys.argv[1:])
    print('All branch verdicts and specified comparisons match.')
