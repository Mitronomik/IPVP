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

    r,t,b = [s[key] for key in ('D-routing-09','D-temporal-09','B-depth-09')]
    route, time, depth = [json.loads((Path(d)/'results'/'summary.json').read_text()) for d in dirs]
    for k in ('prediction','timing','practical','decision','passed'):
        equal(r[k],route[k])
    p = route['panels'][1]
    for k,rec in r['gain'].items():
        if k in ('without_choice_fee','mse_gain_vs_H'):
            continue
        same(rec,p['gains'][k])
        for a,b0 in zip(rec['series'],p['gains'][k]['by_series'],strict=True):
            equal(a,b0)
    for k,v in r['net'].items():
        equal(v,p['policies'][k]['net_pair'])
    for k in ('benefit','net'):
        same(r['scores'][k]['gain'],route['scores'][k]['gain'])
        for key in ('n','error','baseline_error'):
            equal(r['scores'][k][key],route['scores'][k][key])
    for key in ('better','worse','tied'):
        equal(r['scores']['outcomes'][key],route['scores']['outcomes'][key])
    same(r['feasible_at_budget'],p['bounds']['fixed_budget']['gain_vs_V'])
    for k in ('H_switched','vetoed','vetoed_effective','switched','movable','moved_effective'):
        equal(r['choices'][k],p['effects'][k])
    for key in ('null_ok','primary','replication','adaptation','comparison','uniform','declines'):
        assert t[key]==time[key],key
    for world,by_mode in t['cells'].items():
        same(t['stable_minus_triple'][world],time['stable_minus_triple'][world])
        for mode,actual in by_mode.items():
            expected = time['cells'][world][mode]
            for k,val in expected.items():
                if k=='estimates':
                    for name,v in val.items():
                        same(actual[k][name],v)
                else:
                    assert actual[k]==val,(world,mode,k)
    for key in ('primary','separation','checks','additional'):
        assert b[key]==depth[key],key
    for key in ('base','new','held'):
        actual, expected = b['panels'][key], depth['panels'][key]
        for k in ('passing','preserved','both'):
            equal(actual[k],expected[k])
        for k in ('vs_teacher','vs_blind','vs_direct','vs_random','vs_force_first','vs_force_second',
                  'charged_vs_teacher','vs_O','mac_ratio','split_gain','less_excess','mse_change',
                  'split_gain_low','split_gain_mid','split_gain_high','vs_force_C','vs_force_I',
                  'paid_C','paid_I','mandatory_vs_C','mandatory_vs_I','vs_joint_pay','vs_joint_offer',
                  'vs_flat','vs_weighted','vs_full','charge_gain','charged_vs_rule'):
            same(actual['estimates'][k],expected['estimates'][k])


if __name__ == '__main__':
    if len(sys.argv)!=4 or not __debug__:
        raise SystemExit('python3 compare_scores.py ROUTING TEMPORAL DEPTH')
    compare_scores(json.loads(Path(__file__).with_name('summary.json').read_text()), sys.argv[1:])
    print('All branch verdicts and specified comparisons match.')
