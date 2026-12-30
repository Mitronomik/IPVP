"""Independent check of every legal W0 counterfactual, using only H21 weights and the ledger.

Collect the Full state before each step. Then evaluate all legal deviations, advancing
their own clocks in parallel and freezing each expired trajectory at its last return.
No imports from Life-H21, Life-H22 or time22.
"""
from pathlib import Path
import sys
import hashlib

import numpy as np


def historical_score(w, d, i, t, action, history):
    x = np.empty((len(i), 21))
    a = d['alarm'][i, t]
    x[:, :2] = 5 * a
    x[:, 2] = 8 * np.hypot(*a.T)
    x[:, 3:6] = 10 * d['sigma'][i, t]
    x[:, 6] = d['width'][i] / 6
    current = np.array([-1, 0, 0, 0, 0, 0, 0, 1, 2])[action]
    cue = d['cue'][i, t]
    for j in range(3):
        x[:, j + 7] = current == j
        x[:, j + 10] = cue == j
    x[:, 13] = current == cue
    x[:, 14] = action - 1 == d['loc'][i, t]
    x[:, 15:] = history
    h = np.tanh(np.einsum('ij,jk->ik', x, w['final_a']) + w['final_b'])
    raw = np.einsum('ij,jk->ik', h, w['final_c']) + w['final_e']
    return np.column_stack((np.zeros(len(i)), raw / 100))


def advance(d, i, t, action, history, q):
    paid = q > 1
    cue = d['cue'][i, t]
    prev = np.where(t > 0, d['cue'][i, t - 1], -1)
    given = d['proposal'][i, t, q]
    new = np.where(given == -1, action, given)
    error = d['loss'][i, t, new]
    bill = error + .00025 * (new != action) + .0006 * paid
    same = np.where(prev < 0, 0., np.where(prev == cue, 1., -1.))
    z = history.copy()
    measured = d['diag'][i, t, np.maximum(q - 2, 0)]
    compare = paid & (cue != -1)
    z[:, 0] *= np.where(compare, .45, .94)
    z[compare, 0] += np.where(cue[compare] == measured[compare], .55, -.55)
    z[:, 1] = .65 * z[:, 1] + .35 * same
    err = np.minimum(10 * error, 3.)
    z[:, 3] = err - z[:, 2]
    z[:, 2] = .85 * z[:, 2] + .15 * err
    z[:, 4] = same
    z[:, 5] = paid
    return new, z, bill


def counters(w, d):
    n, ticks = d['cue'].shape
    idx = np.arange(n)
    actions = np.zeros((n, ticks + 1), int)
    history = np.zeros((n, ticks + 1, 6))
    spent = np.zeros_like(actions)
    for t in range(ticks):
        q = d['route'][:, t, 0]
        cur, trace, bill = advance(d, idx, t, actions[:, t], history[:, t], q)
        np.testing.assert_array_equal(cur, d['action'][:, t, 0])
        np.testing.assert_allclose(bill, d['J'][:, t, 0], rtol=0, atol=1e-14)
        spent[:, t + 1] = spent[:, t] + (q >= 2)
        actions[:, t + 1], history[:, t + 1] = cur, trace
    assert spent.max() <= 16 and (d['route'][:, 0, 0] != 1).all()
    ii, tt = np.indices((n, ticks)).reshape(2, -1)
    scores = historical_score(w, d, ii, tt, actions[ii, tt], history[ii, tt])
    legal = np.ones((n, ticks, 5), bool)
    legal[:, 0, 1] = False
    legal[:, :, 2:] = spent[:, :-1, None] < 16
    i, start, first = np.nonzero(legal)
    active = actions[i, start]
    carried = history[i, start]
    used = spent[i, start]
    balance = np.zeros(len(first))
    by_route = np.zeros_like(legal, dtype=float)
    deltas = []
    for offset in range(12):
        live = start + offset < ticks
        ids = i[live]
        now = start[live] + offset
        a, c = active[live], carried[live]
        if offset == 0:
            route = first
        else:
            score = historical_score(w, d, ids, now, a, c)
            # Absolute clock and budget on this branch, including its initial payment.
            score[used[live] >= np.minimum(16, 1 + now // 3), 2:] = np.inf
            route = np.argmin(score, axis=1)
        ac, hist, inc = advance(d, ids, now, a, c, route)
        active[live], carried[live] = ac, hist
        used[live] += route >= 2
        assert used.max() <= 16
        balance[live] += inc
        if offset in (0, 3, 11):
            by_route[legal] = balance
            deltas.append(by_route - by_route[..., :1])
    return legal, np.stack(deltas, axis=2), scores.reshape(n, ticks, 5)


def verify(root, frozen):
    path = frozen / 'models.npz'
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    assert sha == 'c5899b7723153459f9b754589a1978a6060ce3d4009b90583cab988661280979'
    print('H21 models.npz SHA256', sha)
    with np.load(path, allow_pickle=False) as data:
        w = {k: data[k] for k in ('final_a', 'final_b', 'final_c', 'final_e')}
    for panel in ('test', 'confirm'):
        with np.load(root / (panel + '.npz'), allow_pickle=False) as raw:
            keys = ('cue', 'route', 'action', 'J', 'diag', 'proposal', 'loss', 'alarm', 'loc', 'sigma')
            d = {k: raw[k][:, 0] for k in keys}
            d['width'] = raw['width']
            assert raw['modes'][0] == 'full' and d['cue'].shape == (128, 48)
            assert raw['worlds'][0] == 'main'
            a, b = raw['bounds'].T
            t = np.arange(48)
            expected = (t < a[:, None]) | (t >= b[:, None])
            np.testing.assert_array_equal(raw['high'], expected)
            cue = d['cue']
            np.testing.assert_array_equal(cue[:, 0], -1)
            np.testing.assert_array_equal(cue[:, 1:] == raw['witness'][:, :-1], raw['honest'][:, 1:])
            read = np.where(cue == 0, d['loc'] + 1, cue + 6)
            read[:, 0] = -1
            np.testing.assert_array_equal(d['proposal'][:, :, 1], read)
            print(panel, 'W0 phases, memory integrity and proposed corrections verified')
        legal, target, legacy = counters(w, d)
        with np.load(root / (panel + '-shadow.npz'), allow_pickle=False) as shadow:
            np.testing.assert_array_equal(shadow['valid'], legal)
            scores = shadow['legacy']
            np.testing.assert_allclose(legacy, scores, rtol=0, atol=2e-13)
            print(panel, 'legal initial choices', int(legal.sum()), 'legacy max |err|',
                  float(np.max(np.abs(scores - legacy))))
            for h, got, ref in zip((1, 4, 12), target.transpose(2, 0, 1, 3),
                                   shadow['truth'].transpose(2, 0, 1, 3)):
                delta = np.abs(got[legal] - ref[legal])
                np.testing.assert_allclose(got[legal], ref[legal], rtol=0, atol=2e-13)
                print(panel, 'h', h, 'counterfactual sums verified', len(delta),
                      'max |err|', float(delta.max()))


if __name__ == '__main__':
    if len(sys.argv) != 3 or not __debug__:
        raise SystemExit('python3 -B replay_shadow22.py LIFE_RESULTS LIFE21_RESULTS')
    verify(Path(sys.argv[1]), Path(sys.argv[2]))
