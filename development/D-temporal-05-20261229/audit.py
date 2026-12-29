"""Reconstruct choices and metrics with NumPy, without training code or PyTorch."""
import csv
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

PARENT = Path(__file__).resolve().parent.parent
PREV = PARENT / 'D-temporal-04-20261229'
if not PREV.exists():
    PREV = PARENT / 'time4'
spec = importlib.util.spec_from_file_location('audit_four', PREV/'audit.py')
four = importlib.util.module_from_spec(spec)
spec.loader.exec_module(four)


def compare(value, stored):
    assert abs(float(value)-float(stored)) < 1.e-12, (value, stored)


def gate_audit(d, gate):
    history = d['history'].reshape(-1, 12)
    l, r = four.recommend(history), four.recommend(history[:, -3:])
    np.testing.assert_array_equal(l, d['L'].ravel())
    np.testing.assert_array_equal(r, d['R'].ravel())
    features = four.embedding(history, l)
    scores = four.forward(gate, 'agent', features, l == r)
    np.testing.assert_array_equal(scores[:, 1] > scores[:, 0]+.15, d['buy'].ravel())


def selector_audit(d, chosen, role, weights, reverse):
    # Rebuild pre-decision inputs from cumulative counts over recorded purchases.
    records = []
    for row, when in enumerate(d['buy']):
        selected = chosen[row, when]
        reading = np.where(selected == role[row, when], d['I'][row, when], d['C'][row, when])
        won = reading == d['phase'][row, when]
        match = reading == d['L'][row, when]
        code = 4*selected + 2*won + match
        cumulative = np.vstack([np.zeros((1, 8)), np.eye(8)[code].cumsum(axis=0)])
        counts = []
        for w in (4, 12, 32):
            idx = np.arange(len(selected))
            delta = cumulative[idx]-cumulative[(idx-w).clip(min=0)]
            counts.append(delta.reshape(-1, 2, 4)/np.sqrt(w))
        records.append(np.concatenate(counts, axis=2))
    x = np.concatenate(records)
    scores = []
    for i in [0, 1]:
        z = x[:, [i, 1-i]].reshape(-1, 24)
        for k in ('0', '2', '4'):
            z = z @ weights[k+'.weight'].T + weights[k+'.bias']
            if k != '4':
                z = np.tanh(z)
        scores.append(z[:, 0])
    diff = (scores[1] - scores[0]) * (-1 if reverse else 1)
    saved = chosen[d['buy']]
    expected = np.where(diff == 0, d['coin'][d['buy']], diff > 0)
    np.testing.assert_array_equal(saved, expected)
    return int(len(saved))


def timing(selected, post):
    first = []
    incomplete = 0
    for use, mask in zip(selected, post):
        seq = use[mask]
        end = next((t for t in range(8, min(len(seq), 32)+1) if sum(seq[t-8:t]) >= 6), 33)
        first.append(end)
        incomplete += int(end == 33 and len(seq) < 32)
    return np.mean(np.array(first) <= 32), np.minimum(first, 32).mean(), incomplete


def one(seed, base, metrics, line):
    d = four.data(base/f'events_{seed}.npz')
    w = four.data(base/f'weights_{seed}.npz')
    gate = four.data(PREV/'results'/f'weights_{seed-10200}.npz')
    assert d['history'].shape == (48, 192, 12)
    phase, paid, action = d['phase'], d['buy'], d['action']
    assert action.shape == (2, 3, 48, 192)
    assert np.all(d['switch'])
    assert np.all((d['S'] >= 80) & (d['S'] <= 112))
    assert np.sum(d['start']) == 24
    for column in ('start', 'S'):
        z = d[column].reshape(-1, 8)
        assert np.all(z == z[:, :1])
    np.testing.assert_array_equal(phase, np.where(d['shift'], d['new'], d['old']))
    assert np.all(action[:, :, ~paid] == -1)
    assert np.all(np.isin(action[:, :, paid], [0, 1]))
    assert np.all(action[:, 1, paid] == d['coin'][paid])
    pre = np.arange(192) < d['S'][:, None]
    np.testing.assert_array_equal(action[0][:, pre], action[1][:, pre])
    gate_audit(d, gate)

    l = d['L'] == phase
    i, c = d['I'] == phase, d['C'] == phase
    total = lambda x: x.reshape(6, 8, 192).sum(axis=1)
    np.testing.assert_array_equal(total(i), total(c))
    np.testing.assert_array_equal(total(l & c), np.minimum(total(l), total(i)))
    assert np.all(d['C'][~l & ~c] == d['L'][~l & ~c])
    for name, mask in [('I', i), ('C', c)]:
        compare(mask.mean(), line['sensor_'+name])
        compare(mask[l].mean(), line['right_L_'+name])
        compare(mask[~l].mean(), line['wrong_L_'+name])
    windows = dict(before=paid & pre & (np.arange(192) >= d['S'][:, None]-48),
                   early=paid & ~pre & (np.arange(192) < d['S'][:, None]+16),
                   late=paid & (np.arange(192) >= 144), choice_I=paid)
    n = 0
    for m, mode in enumerate(('stable', 'change')):
        role = d['start'][:, None] ^ ((~pre) & bool(m))
        n += selector_audit(d, action[m, 0], role, w, False)
        n += selector_audit(d, action[m, 2], role, w, True)
        values = {}
        for label, chosen in [('A', 0), ('B', 1), ('I', role), ('C', 1-role), ('coin', d['coin']),
                              ('net', action[m, 0]), ('empty', action[m, 1]), ('swapped', action[m, 2]),
                              ('L', -1), ('half', -1)]:
            use_i = chosen == role
            pick = np.where(use_i, d['I'], d['C'])
            win = np.where(paid, pick, d['L']) == phase
            if label == 'L':
                win = l
            if label == 'half':
                win = np.where(paid, (i.astype(float)+c)/2, l)
            row = metrics[seed, mode, label]
            purchases = int(paid.sum()) if label != 'L' else 0
            cost = .15 * purchases / paid.size
            for key, v in [('requests', purchases), ('accuracy', win.mean()), ('cost', cost),
                           ('value', win.mean()-cost), ('corrected', win[paid & ~l].mean()),
                           ('damaged', 1-win[paid & l].mean()), ('paid_accuracy', win[paid].mean())]:
                compare(v, row[key])
            values[label] = win.mean()-cost
            if label != 'L':
                for key, mask in windows.items():
                    compare(.5 if label == 'half' else use_i[mask].mean(), row[key])
            if label not in ('L', 'half'):
                for key, val in zip(('by32', 'delay32', 'incomplete'), timing(use_i, paid & ~pre)):
                    compare(val, row[key])
        gain = values['net'] - values['half']
        net = action[m, 0] == role
        before, late, early = [net[windows[k]].mean() for k in ('before', 'late', 'early')]
        if m == 0:
            for k, v in zip(('gain', 'late', 'early'), [gain, late, early]):
                compare(v, line['stable_'+k])
    blind = (action[1, 1] == role)[windows['late']].mean()
    results = [gain, before, late, late-early, late-blind]
    for k, v in zip(('gain', 'before', 'late', 'recovery', 'memory'), results):
        compare(v, line[k])
    ok = np.all(np.array(results) >= [.006, .60, .60, .15, .08])
    assert str(bool(ok)) == line['passed']
    return results, ok, n


def audit(base):
    with (base/'metrics.csv').open() as f:
        metrics = {(int(r['seed']), r['mode'], r['policy']):r for r in csv.DictReader(f)}
    with (base/'lines.csv').open() as f:
        lines = {int(r['seed']):r for r in csv.DictReader(f)}
    assert len(lines) == 13 and len(metrics) == 260
    raw = [one(k, base, metrics, lines[k]) for k in range(850501, 850514)]
    vals, ok, count = zip(*raw)
    saved = json.loads((base/'summary.json').read_text())
    means = np.mean(vals, axis=0)
    se = 2.178813 * np.std(vals, axis=0, ddof=1) / np.sqrt(13)
    for k, a, b in zip(('gain', 'before', 'late', 'recovery', 'memory'), means, se):
        for name, number in [('mean', a), ('lo', a-b), ('hi', a+b)]:
            compare(number, saved['estimates'][k][name])
    assert saved['passed'] == sum(ok)
    good = np.all(means-se > [0, .5, .5, 0, 0])
    assert saved['lower_bounds_met'] == good
    assert saved['decision'] == (good and sum(ok) >= 10)
    print('Gate decisions verified:', 13*48*192)
    print('Net and swapped decisions verified in both worlds:', sum(count))
    print('Equal precision in each group, shared prefixes, 260 metric rows and decision verified.')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    audit(Path(sys.argv[1]))
