"""Paired descriptive checks in addition to the pre-specified decision."""
from pathlib import Path
import csv
import json
import sys
import numpy as np


def t13(v):
    assert len(v) == 13
    m = float(np.mean(v))
    d = 2.178813*float(np.std(v, ddof=1))/np.sqrt(13)
    return dict(mean=m, low=m-d, high=m+d)


def details(folder):
    with (folder/'metrics.csv').open() as f:
        rows = list(csv.DictReader(f))
    out = {}
    for mode in ('stable','change'):
        by_policy = {}
        for arm in ('net','coin','empty','I','C','rule','auto','threshold'):
            r = [row for row in rows if row['policy']==arm and row['mode']==mode]
            by_policy[arm] = {k: t13([float(y[k]) for y in r])
                              for k in ('reward','accuracy','rate_I','before','early','late',
                                        'paid_sensor','paid_final','reject_on_L','reject_on_sensor',
                                        'repaired','damaged')}
        out[mode] = by_policy
    per_line = []
    for key in range(860601,860614):
        with np.load(folder/f'events_{key}.npz', allow_pickle=False) as d:
            paid = d['buy']
            L, truth = d['L'], d['phase']
            correct = L == truth
            role = d['start'][:,None] ^ (np.arange(192) >= d['S'][:,None])
            choice = d['action'][1,0]
            accepted = choice >= 2
            sensor = np.where(choice % 2 == role,d['I'],d['C'])
            disagree = (sensor != L) & paid
            final = np.where(accepted,sensor,L)
            line = dict(initial_L=correct[paid].mean(),
                        reject_disagree=(~accepted)[disagree].mean(),
                        rescue_count=int(((~accepted)&disagree&correct).sum()),
                        missed_count=int(((~accepted)&disagree&(sensor == truth)).sum()),
                        reject_neither=int(((~accepted)&disagree&~correct&(sensor != truth)).sum()),
                        low_I=(choice % 2 == role)[paid & (d['confidence'] < .75)].mean(),
                        high_I=(choice % 2 == role)[paid & (d['confidence'] >= .75)].mean())
            assert line['rescue_count']-line['missed_count']==int(
                (final[paid]==truth[paid]).sum()-(sensor[paid]==truth[paid]).sum())
            for k in ('I','C'):
                advice = d[k]
                line[k+'_copy_error'] = (advice == L)[paid & ~correct].mean()
                line[k+'_right_when_L_wrong'] = (advice == truth)[paid & ~correct].mean()
                line[k+'_wrong_when_L_right'] = (advice != truth)[paid & correct].mean()
            per_line.append(line)
    out['diagnostics'] = {k:t13([r[k] for r in per_line]) for k in per_line[0]}
    out['total_rejections'] = {k:sum(r[k] for r in per_line)
                               for k in ('rescue_count','missed_count','reject_neither')}
    return out


if __name__ == '__main__':
    print(json.dumps(details(Path(sys.argv[1])),indent=2,allow_nan=False))
