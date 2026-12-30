"""Recompute Open-M-P18 measurements using only the archived files and stdlib."""
from base64 import b64decode
from collections import deque
import csv
import gzip
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean
import struct
import sys

SEEDS = (2910101, 2910102, 2920101, 2920102, 2930101, 2930102)
MODES = ('search', 'window', 'full', 'commit', 'current', 'blank', 'shuffled', 'recent')
FORK_KEYS = ('purchase_gain', 'record_gain', 'journal_gain', 'gain')
COST = 0.002


def expect(condition, label):
    if not condition:
        raise ValueError(label)


def same(a, b, label):
    if isinstance(a, float):
        ok = isfinite(a) and isclose(a, b, rel_tol=0, abs_tol=1e-12)
    else:
        ok = a == b
    expect(ok, f'{label} {a!r} vs {b!r}')


def choice(scores, tie):
    if scores[0] == max(scores):
        return 0
    return tie + 1 if scores[1] == scores[2] else scores.index(max(scores))


def plan_check(mode, event, tie, records, outstanding):
    plan = event['plan']
    same(bool(plan), mode not in MODES[:2] and event['eligible'], 'eligibility')
    if not plan:
        return outstanding
    t = event['t']
    history = 0 if mode == 'blank' else min(records, 12) if mode == 'recent' else records
    width = max(history, 1) + 1
    raw = b64decode(plan['weights_f32le'], validate=True)
    weights = struct.unpack('<' + str(2 * width) + 'f', raw)
    for head in (weights[:width], weights[width:]):
        expect(all(0 <= x <= 1 for x in head) and abs(sum(head) - 1) < 1e-6,
               'invalid attention')
        if not history:
            same(head, (0.0, 1.0), 'null slot')
    prev = outstanding[1] if outstanding and t - outstanding[0] < 49 else None
    same(plan['prior'], prev, 'prior intention')
    values = plan['scores']
    expect(len(values) == 12 and all(map(isfinite, values)), 'action values')
    best = choice(values[:3], tie)
    then = None
    if prev is None:
        if t < 319 and event['left'] > 0:
            then = choice(values[3+3*best:6+3*best], tie)
    elif mode == 'commit' or (mode != 'current' and values[best] - values[prev] <= COST):
        best = prev
    same(plan['action'], best, 'action')
    same(event['extra'], best - 1, 'voluntary purchase')
    same(plan['revised'], prev is not None and best != prev, 'revision')
    same(plan['next'], then, 'next intention')
    return None if then is None else (t, then)


def verify_life(tape, mode, metrics):
    data = tape['traces'][mode]
    c, d, e = tape['cuts']
    same(len(data), 320, 'length')
    expect(64 <= c < 89 and 160 <= d < 185 and 216 <= e < 233, 'phase boundaries')
    bought, paid, left, errors = [], [], 120, []
    revisions = []
    intent = None
    window = [deque(maxlen=12), deque(maxlen=12)]
    correct = switched = 0
    address_cost = 0.0
    for t, (row, info) in enumerate(zip(data, tape['external'], strict=True)):
        same(row['t'], t, 'clock')
        j, x = row['channel'], row['extra']
        expect(j in (-1, 0, 1) and x in (-1, 0, 1), 'invalid address')
        amount = int(j >= 0) + int(row['audit'] >= 0)
        left -= amount
        same(amount, row['spent'], 'charge')
        same(left, row['left'], 'balance')
        expect(left >= 0, 'overdraft')
        intent = plan_check(mode, row, info['tie'], len(paid), intent)
        if row['plan'].get('revised'):
            revisions.append(t)
        if j >= 0:
            paid.append(t)
        if x >= 0:
            expect(j == x and row['eligible'], 'voluntary eligibility')
            bought.append(t)
        actual = info['majority'] if j < 0 else info['replies'][j]
        same(row['answer'], actual, 'service')
        errors.append(info['clean'][actual])
        same(row['error'], errors[-1], 'clean score')
        if mode == 'full':
            if x >= 0:
                a, b = [mean(q) if q else 0 for q in window]
                j = info['tie'] if a == b else int(b > a)
                switched += j != x
                correct += j == row['role']
                actual = info['replies'][j]
            if j >= 0:
                window[j].append(int(actual != info['majority']))
            address_cost += info['clean'][actual] + COST * amount
    if mode == 'full':
        ref = metrics['same_cost_window']
        same(address_cost / 320, ref['J'], 'matched cost')
        same(correct, ref['correct'], 'matched address')
        same(switched, ref['switched'], 'matched changes')
        same(sum(data[i]['extra'] == data[i]['role'] for i in bought),
             metrics['correct_extra'], 'full address')

    def returned(start, end):
        role = data[start]['role']
        hits = [t for t in bought if start <= t < min(start + 80, end)
                and data[t]['extra'] == role]
        return len(hits) >= 3 and hits[0] < start + 48

    old = data[c]['role']
    last = [data[t]['channel'] for t in paid if c <= t < d][-8:]
    focus = old >= 0 and last.count(old) >= 6 and len(last) - last.count(old) <= 1
    exchange = data[d]['role'] != data[e]['role']
    cycle = focus and returned(d, e if exchange else 320)
    again = exchange and returned(e, 320)
    tail = [i for i in bought if i >= 224 and data[i]['role'] >= 0]
    amounts = dict(error=mean(errors), spent=120-left, J=mean(errors) + COST*(120-left)/320,
                   extra=len(bought), revisions=len(revisions), focused=focus,
                   cycle=cycle, return_e=again, double_cycle=cycle and again,
                   extra96=sum(i >= 224 for i in bought)/96,
                   extra64=sum(i >= 256 for i in bought)/64,
                   tail_n=len(tail), tail_correct=sum(data[i]['role'] == data[i]['extra'] for i in tail))
    for k, v in amounts.items():
        same(v, metrics[k], k)

    for field, visits in [('paid_fork', bought), ('revision_fork', revisions)]:
        candidates = [i for i in visits if d <= i < d+48 and i+49 <= 320]
        first = candidates[0] if candidates and mode == 'full' and tape['path'] == 'S' else None
        fork = metrics[field]
        same(first, None if fork is None else fork['t'], field)
        if first is not None and field == 'paid_fork':
            same(fork['future'], 48, 'horizon')
            same(fork['initial_charge'], data[first]['spent'], 'first payment')
            same(fork['address'], data[first]['extra'], 'fork address')

    return dict(seed=tape['seed'], path=tape['path'], mode=mode, **amounts, d=d,
                left_before_d=data[d-1]['left'],
                zero_at=next((i for i, v in enumerate(data) if v['left']==0), None),
                eligible_48=sum(v['eligible'] for v in data[d:d+48]),
                extra_48=sum(d<=i<d+48 for i in bought),
                revisions_48=sum(d<=i<d+48 for i in revisions),
                same_cost=address_cost/320 if mode == 'full' else None)


def read_tape(folder, seed, path):
    key = f'decisions-{seed}-{path}.json.gz'
    files = sorted(folder.glob(key+'*'))
    expect(files and (len(files) == 1 and files[0].name == key or
                     [f.name for f in files] == [f'{key}.part{i:02}' for i in range(len(files))]),
           'missing or duplicated trace')
    tape = json.loads(gzip.decompress(b''.join(p.read_bytes() for p in files)))
    same((seed, path, 101), (tape['seed'], tape['path'], tape['index']), 'identity')
    same(set(tape['traces']), set(MODES), 'panel')
    return tape


def verify_model(model, seed):
    same((model['seed'], model['schema'], model['model'], model['episodes']),
         (seed, 'Open-M1', 'base', 64), 'model identity')
    raw = json.dumps(model['weights'], sort_keys=True, allow_nan=False).encode()
    same(sha256(raw).hexdigest(), model['base_id'], 'weights')
    expect(len(model['mse']) == 8 and all(map(isfinite, model['mse'])) and
           model['examples'] > 0, 'training')


def audit(root, destination=None):
    raw = json.loads((root/'metrics.json').read_text())
    panel = {(r['seed'],r['path'],r['mode']): r for r in raw}
    summary = json.loads((root/'summary.json').read_text())
    same((summary['seeds'], summary['scenarios'], summary['index']),
         (list(SEEDS), list('SLX'), 101), 'design')
    same((len(panel), len(raw), summary['rows']), (144, 144, 144), 'rows')
    checked = []
    for seed in SEEDS:
        verify_model(json.loads((root/f'model-{seed}.json').read_text()), seed)
        for path in 'SLX':
            tape = read_tape(root, seed, path)
            for mode in MODES:
                checked.append(verify_life(tape, mode, panel[seed, path, mode]))
    print('6 model IDs, 18 tapes, 144 trajectories, 46080 decisions OK')
    full = [v for v in checked if v['mode']=='full']
    same(sum(v['extra'] for v in full), summary['full_extra'], 'total purchases')
    same(sum(v['revisions'] for v in full), summary['full_revisions'], 'total revisions')
    for mode in MODES + ('same_cost_window',):
        subset = [v for v in checked if v['mode']==mode] or full
        column = 'same_cost' if mode=='same_cost_window' else 'J'
        same(mean(v[column] for v in subset), summary['loss'][mode], mode)
        if mode != 'full':
            gains = []
            for s in SEEDS:
                gains.append(mean(v[column] for v in subset if v['seed']==s)
                             -mean(v['J'] for v in full if v['seed']==s))
            entry = summary['contrasts'][mode]
            for a,b in zip(gains, entry['diffs'], strict=True):
                same(a,b,'per-seed gain')
            same(mean(gains), entry['gain'], 'gain')
            # The frozen runner counts exact floating-point ties. Ensure a
            # second calculation of J agrees to 1e-12 before checking that rule.
            same(sum(x>0 for x in entry['diffs']), entry['wins'], 'wins')
            same(sum(x==0 for x in entry['diffs']), entry['ties'], 'ties')
            if any(0 < abs(x) <= 1e-12 for x in entry['diffs']):
                print(mode, 'nonzero differences within 1e-12 of a tie:',
                      [x for x in entry['diffs'] if 0 < abs(x) <= 1e-12])
    print('Budgets, actions, attention normalization, outcomes, matched address costs, contrasts OK')
    for key in FORK_KEYS:
        fork = 'revision_fork' if key == 'gain' else 'paid_fork'
        measured = [panel[s,'S','full'][fork] for s in SEEDS]
        vals = [r[key] for r in measured if r is not None]
        item = summary['forks'][key]
        same(len(vals), item['n'], key)
        same(sum(vals)/6, item['mean_all'], key)
        same(mean(vals) if vals else None, item['mean_observed'], key)
    print('Fork event times, coverage, means of archived gains OK. Branch outcomes require full replay.')
    if destination:
        with destination.open('x', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=checked[0].keys(), lineterminator='\n')
            writer.writeheader()
            writer.writerows(checked)


if __name__ == '__main__':
    if len(sys.argv) not in (2,3):
        raise SystemExit('python3 -B audit_pilot.py RESULTS [NEW_CASES.csv]')
    audit(*map(Path,sys.argv[1:]))
