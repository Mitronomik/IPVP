"""Descriptive cross-checks, added after scoring. No new fitting or threshold tuning."""
import csv
import json
from pathlib import Path
import sys
import numpy as np
from recheck import t13


def cpu(file):
    with open(file, newline='') as src:
        rows = list(csv.DictReader(src))
    assert len(rows) == 728
    lookup = {(int(r['batch']),r['policy'],int(r['seed']),int(r['repeat'])):
              int(r['nanoseconds'])/int(r['n']) for r in rows}
    assert len(lookup) == len(rows)
    out = {}
    for batch in (1,256):
        out[str(batch)] = {}
        def latency(name):
            return np.array([np.median([lookup[batch,name,seed,j] for j in range(7)])
                             for seed in range(46001,46014)])
        ref = latency('teacher')
        for label in ('teacher','student','direct','rule'):
            ns = latency(label)
            out[str(batch)][label] = dict(ns_per_case=np.median(ns), speedup=np.median(ref/ns),
                                     faster=int(sum(ns < ref)))
    return dict(decision_mismatch_max=max(int(r['decision_mismatch']) for r in rows), results=out)


def sensor_check(root):
    # Because correctness of each paid reading is reported even after a rejection,
    # retaining the chosen addresses under a different acceptance rule is valid.
    series = []
    for seed in range(860601, 860614):
        with np.load(root/'results'/f'events_{seed}.npz', allow_pickle=False) as z:
            L, truth, I, C = [z[k] for k in ('L','phase','I','C')]
            paid = z['buy'].astype(bool)
            role = z['start'][:,None] ^ (np.arange(192) >= z['S'][:,None])
            choice = z['action'][1]
            conf = z['confidence']
        good = L == truth
        exact = (good[~paid].sum() + .75*paid.sum())/paid.size - .15*paid.mean()
        row = dict(seed=seed, exact_random_auto=exact)
        for label, code in zip(('net','coin','empty','I','C','rule'), choice, strict=True):
            tip = np.where(code%2 == role, I, C)
            right = tip == truth
            row[label+'_paid_hits'] = int(right[paid].sum())
            row[label+'_auto'] = np.where(paid, right, good).mean() - .15*paid.mean()
            row[label+'_threshold'] = np.where(paid & (conf < .75), right, good).mean() - .15*paid.mean()
            row[label+'_as_run'] = np.where(code >= 2, right, good).mean() - .15*paid.mean()
            if label == 'net':
                reject = (code < 2) & paid & (L != tip)
                row['saved'] = int((reject & good).sum())
                row['lost'] = int((reject & right).sum())
                row['neither'] = int((reject & ~right & ~good).sum())
        # Averaging the two fixed-source policies integrates out an independent
        # address draw exactly because the threshold never reads the address history.
        row['exact_random_threshold'] = .5*(row['I_threshold']+row['C_threshold'])
        row['threshold_vs_expected_random'] = row['net_threshold']-row['exact_random_threshold']
        row['auto_vs_expected_random'] = row['net_auto'] - exact
        row['auto_coin_vs_expected_random'] = row['coin_auto'] - exact
        row['net_address_gain_same_threshold'] = row['net_threshold']-row['coin_threshold']
        row['threshold_on_net_vs_on_rule'] = row['net_threshold']-row['rule_threshold']
        row['threshold_on_net_vs_net'] = row['net_threshold']-row['net_as_run']
        assert np.isclose(exact, .5*(row['I_auto']+row['C_auto']))
        assert np.isclose((row['net_as_run']-row['net_auto'])*paid.size, row['saved']-row['lost'])
        series.append(row)
    est = {k:t13([row[k] for row in series]) for k in series[0] if k!='seed'}
    counts = {k:sum(r[k] for r in series) for k in ('saved','lost','neither')}
    return dict(estimates=est, counts=counts, lines=series)


if __name__ == '__main__':
    if len(sys.argv) not in (3,4) or not __debug__:
        raise SystemExit('python3 diagnostic.py TEMPORAL DEPTH [SECOND_CSV]')
    data = dict(temporal=sensor_check(Path(sys.argv[1])), cpu=cpu(Path(sys.argv[2])/'latency.csv'))
    if len(sys.argv)==4:
        data['cpu_repeat'] = cpu(sys.argv[3])
    print(json.dumps(data, indent=2, allow_nan=False))
