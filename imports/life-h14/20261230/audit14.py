"""Independent Life-H14 event replay. No imports from life14, life02 or analyze.

Uses the SHA-pinned D0 environment, model initialisation, growth and gradient.
Reconstructs trials and memory, refits a ridge readout using augmented least
squares, and scores archived RNN tensors with a separate forward pass.
"""
from argparse import ArgumentParser
from copy import deepcopy
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import sys
import numpy as np


HERE = Path(__file__).resolve().parent
OLD = HERE.parents[1] / 'life-02' / '20261229'
if not OLD.is_dir():
    OLD = HERE.parents[1] / 'Life02'
L02 = '8ebc12d0196c783dfa86caf1194b147782cbd18ea99f33f134b07b2019b1f55e'
FIRST = '9995bd415407c2f1a750d0faea18f3c7551e476ec16903212205b38d4007c50e'
D0 = 'D-open/development/D-20261228-01/d0.py'
NAMES = 'net hold open slow v02'.split()
COLS = ('n available ask admit accepted start end mac extra pre post mse0 mse1 '
        'parent_error trial_error estimate lr op first fresh_parent fresh_child '
        'worst_archive_ratio').split()
PRICE = 5e-10
TRAIN = range(2026123011, 2026123014)
TEST = range(2026123021, 2026123024)
ARCHIVE = range(2026122902, 2026122905)
RATES = (.015, .03, .06, .12, .24)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(path, pin, root):
    if digest(path) != pin:
        raise ValueError('manifest mismatch ' + path.name)
    seen = set()
    for entry in path.read_text().splitlines():
        expected, name = entry.split('  ', 1)
        if name in seen or digest(root / name) != expected:
            raise ValueError('file mismatch ' + name)
        seen.add(name)
    return seen


def load_d0():
    checked = verify(OLD / 'SHA256SUMS', L02, OLD)
    assert D0 in checked and 'life02.py' in checked
    assert {f'raw/{s}-{i:02}.npz' for s in ARCHIVE for i in range(16)} <= checked
    sys.path.insert(0, str((OLD / D0).parent))
    import d0
    assert Path(d0.__file__).resolve() == (OLD / D0).resolve()
    return d0, len(checked)


def arrayfile(path):
    with np.load(path, allow_pickle=False) as data:
        out = {k: data[k] for k in data.files}
        assert len(out) == len(data.files) and all(np.isfinite(v).all() for v in out.values())
        return out


def check(a, b, tol=1e-12):
    delta = float(np.max(np.abs(np.asarray(a) - np.asarray(b))))
    assert np.shape(a) == np.shape(b) and delta <= tol, (np.shape(a), np.shape(b), delta)
    return delta


def size(n):
    return n*n + 7*n + 2


def packed(model):
    flat = np.concatenate([a.flatten() for a in model.arrays()])
    return np.pad(flat, (0, 230 - len(flat)))


def parts(w, n):
    assert n in (3, 6, 9, 12) and not w[size(n):].any()
    a, b, c, bias, out = np.split(w[:size(n)], np.cumsum([4*n, n*n, 2*n, n]))
    return a.reshape(n, 4), b.reshape(n, n), c.reshape(2, n), bias, out


def exams(w, n, panels):
    """Combine both laws in one batch and use column states."""
    a, b, c, bias, out = parts(w, n)
    xs, ys = (np.concatenate(blocks) for blocks in zip(*panels))
    h = np.zeros((n, len(xs)))
    pred = np.empty_like(ys)
    for t, frame in enumerate(xs.swapaxes(0, 1)):
        h = np.tanh(a @ frame.T + b @ h + bias[:, None])
        pred[:, t] = (c @ h).T + out
    return ((pred - ys)**2).reshape(2, -1).mean(1)


def rng(seed, line, step, key):
    return np.random.default_rng([seed, line, step, key])


def switch(seed, line):
    return int(rng(seed, line, 0, 60).integers(8, 13))


@dataclass
class State:
    model: object
    rate: float = .06
    prev: float = 0.
    flags: list = field(default_factory=list)
    tries: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=int))
    wins: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=int))

    def remember(self, before, after):
        self.prev = after
        self.flags = self.flags[-2:] + [after > .01 and after > .90 * before]

    def slow(self):
        return len(self.flags) == 3 and sum(self.flags) >= 2


def archived(d0, seed, line):
    z = arrayfile(OLD / 'raw' / f'{seed}-{line:02}.npz')
    doc = json.loads(z['journal'].tobytes())
    assert (doc['seed'], doc['line']) == (seed, line)
    pos = 12 * len(doc['modes']) + doc['modes'].index('v02')
    widths = z['widths'].flatten().astype(int)
    start, n = int(size(widths[:pos]).sum()), int(widths[pos])
    flat = z['weights'][start:start + size(n)]
    s = State(d0.RNN(*(x.copy() for x in parts(flat, n))))
    for g, event in enumerate(doc['events'][:12], 1):
        assert event['g'] == g
        e = event['events']['v02']
        op = ['grow', 'rate', 'weights'].index(e['operation'])
        s.tries[op] += 1
        s.wins[op] += int(e['accepted'])
        s.rate = e['lr']
        s.remember(e['before'], e['first'][0])
    assert sum(s.tries) == 12 and doc['events'][11]['history'] == [1, 9, 10, 11]
    return s


def dataset(obs, history):
    batch = tuple(np.concatenate([v[:24]] + [x[j][:4] for x in history])
                  for j, v in enumerate(obs))
    return (batch, tuple(v[24:36] for v in obs), tuple(v[36:] for v in obs),
            [tuple(v[36:40] for v in old) for old in history])


def proposal(s, random, legacy):
    n = s.model.n
    op, lr = 0, s.rate
    if legacy:
        eligible = np.array([s.slow() and n < 12, True, True])
        score = (s.wins + 1) / (s.tries + 2) * eligible
        probs = .8 * score / score.sum() + .2 * eligible / eligible.sum()
        op = int(random.choice(3, p=probs))
    if op == 0:
        child = s.model.grow(3, random, cap=12) if n < 12 else None
    else:
        child = deepcopy(s.model)
        if op == 1:
            lr = float(random.choice([r for r in RATES if r != lr]))
        else:
            for a in child.arrays():
                a += random.normal(scale=.012, size=a.shape)
    return op, child, lr


def advance(s, mode, panels, random, predictor=None):
    batch, val, fresh, memory = panels
    p, legacy = s.model, mode == 'v02'
    n = p.n
    op, child, lr = proposal(s, random, legacy)
    if child is not None and op == 0:
        check(child.forward(val[0])[0], p.forward(val[0])[0])
    before = p.loss(val)
    for _ in range(6):
        p.train(batch, s.rate)
    after = p.loss(val)
    features = [n, s.rate, before, after, before - after, after / (before + 1e-12),
                s.prev, after - s.prev, sum(s.flags) / max(1, len(s.flags))]
    score = predictor(features) if mode == 'net' else 0.
    ask = n < 12 and (mode == 'open' or (legacy and op == 0) or
                      (mode == 'slow' and s.slow()) or (mode == 'net' and score > 0))
    # MACs per trajectory. Six BPTT steps cost 18 forward passes.
    unit = 10 * n * (n + 6)
    train = 18 * len(batch[0])
    base = (train + 24) * unit
    extra, first, admit = 0, after, False
    fp = fc = ratio = -1.
    if child is not None:
        for _ in range(6):
            child.train(batch, lr)
        first = child.loss(val)
        other = 10 * child.n * (child.n + 6)
        extra = (train + 12) * other
        if first < after and first <= (.99 if op else .95) * after:
            extra += (12 + 4 * len(memory)) * (unit + other)
            fp, fc = p.loss(fresh), child.loss(fresh)
            pairs = [(p.loss(item), child.loss(item)) for item in memory]
            ratio = max((b/a for a, b in pairs), default=-1.)
            admit = fc < fp and all(b <= a * 1.05 for a, b in pairs)
    take = admit and (legacy or ask)
    if legacy:
        s.tries[op] += 1
        s.wins[op] += int(take)
    if take:
        s.model, s.rate = child, lr
    s.remember(before, after)
    cost = base + (extra if legacy or ask else 0) + (160 if mode == 'net' else 0)
    assert 0 < cost <= 3400000 and s.model.n == n + 3 * int(take and op == 0)
    if not legacy:
        assert base + extra + 160 <= 3400000
    row = [n, n < 12, ask, admit, take, -1 if legacy else base, s.model.n, cost,
           0 if legacy else extra, before, after, 0, 0, 0, 0, score, s.rate, op, first, fp, fc, ratio]
    return row, features, s.model if legacy else p, child if admit else p


def push(history, observation):
    history.append(observation)
    if len(history) > 4:
        history.pop(1)


def training(d0):
    rows, repeated, maxed = [], 0, []
    for seed in TRAIN:
        for line in range(12):
            k = switch(seed, line)
            s = State(d0.RNN.new(3, rng(seed, line, 0, 0)))
            seen, memory = [], []
            for t in range(1, 13):
                obs = d0.world(rng(seed, line, t, 10), 48, 0)
                seen.append(obs)
                advance(s, 'v02', dataset(obs, memory), rng(seed, line, t, 30))
                push(memory, obs)
            if s.model.n == 12:
                maxed.append((seed, line))
            for branch in range(2):
                track, hist = deepcopy(s), list(memory)
                for t in range(1, 21):
                    law = int(branch and t > k)
                    obs = d0.world(rng(seed, line, t, 10), 48, law)
                    if branch == 0 and t <= 12:
                        assert all(np.array_equal(a,b) for a,b in zip(seen[t-1], obs))
                        repeated += 1
                    record, x, p, q = advance(track, 'open', dataset(obs, hist), rng(seed, line, t, 30))
                    if record[1] and (branch == 0 or t > k):
                        target = d0.world(rng(seed, line, t, 70), 64, law)
                        rows.append([seed, line, branch, t, k, *x, p.loss(target), q.loss(target), record[8]])
                    push(hist, obs)
    print('training warmup 36, unavailable at start', maxed)
    print('caveat: stable training continuation repeats', repeated,
          'warmup batches (t=1..12), same proposal seeds')
    return np.array(rows)


def refit(net, rows):
    check(rows, net['rows'])
    x = rows[:, 5:14]
    center, sd = x.mean(axis=0), np.clip(x.std(axis=0), 1e-9, None)
    hidden = np.random.default_rng(2026123031).standard_normal((9, 16)) / 3.
    y = rows[:, 14] - rows[:, 15] - rows[:, 16] * PRICE
    z = np.column_stack((np.tanh((x - center) / sd @ hidden), np.ones(len(x))))
    penalty = np.column_stack((np.sqrt(10) * np.eye(16), np.zeros(16)))
    w = np.linalg.lstsq(np.vstack([z, penalty]), np.r_[y, np.zeros(16)], rcond=None)[0]
    for name, value in zip(['center', 'scale', 'hidden', 'coef', 'intercept'],
                           [center, sd, hidden, w[:16], w[-1]]):
        check(net[name], value)
    return lambda v: np.tanh((v - center) / sd @ hidden) @ w[:-1] + w[-1]


def basic_checks(a, series, line):
    assert set(a) == {'records', 'weights', 'inputs', 'initial', 'ids', 'k'}
    assert a['ids'].tolist() == [ARCHIVE[series], TEST[series], line]
    k = switch(TEST[series], line)
    assert a['k'].shape == () and a['k'] == k and 8 <= k <= 12
    for name, shape in [('records', (5,20,22)), ('inputs', (20,9)), ('weights', (5,21,230))]:
        array = a[name]
        assert array.shape == (2, *shape) and array.dtype == np.float64
        prefix = array[..., :k + int(name == 'weights'), :]
        assert prefix[0].tobytes() == prefix[1].tobytes(), name
    tab = a['records']
    assert np.isin(tab[..., 0], [3,6,9,12]).all()
    assert np.array_equal(tab[..., 1], tab[..., 0] < 12)
    assert np.array_equal(tab[:, :, 1:, 0], tab[:, :, :-1, 6])
    assert np.isin(tab[..., 1:5], [0,1]).all()
    assert np.isin(tab[..., 17], [0,1,2]).all()
    assert np.all(tab[..., 6] == tab[..., 0] + 3 * tab[..., 4] * (tab[..., 17] == 0))
    assert np.all(tab[..., 6] <= 12)
    assert np.all(tab[:, :4, :, 4] == tab[:, :4, :, 2] * tab[:, :4, :, 3])
    assert (tab[..., 2] <= tab[..., 1]).all()
    assert (tab[..., 7] <= 3400000).all() and (tab[..., 7] > 0).all()
    return k


def fork(d0, a, series, line, predict):
    k = basic_checks(a, series, line)
    source, seed = ARCHIVE[series], TEST[series]
    original = archived(d0, source, line)
    init = [original.rate, original.prev, *original.flags, *original.tries, *original.wins]
    check(init, a['initial'], 0)
    assert (a['weights'][:, :, 0] == packed(original.model)).all()
    mx = np.zeros(3)
    for branch in range(2):
        history = [d0.world(rng(source, line, i, 10), 48, 0) for i in [1,10,11,12]]
        states = [deepcopy(original) for _ in NAMES]
        for t in range(1, 21):
            law = int(branch and t > k)
            obs = d0.world(rng(seed, line, t, 10), 48, law)
            batch = dataset(obs, history)
            panels = [d0.world(rng(seed, line, t, 20 + i), 64, i) for i in [0,1]]
            for j, (mode, state) in enumerate(zip(NAMES, states)):
                row, x, p, q = advance(state, mode, batch, rng(seed, line, t, 30), predict)
                record = a['records'][branch, j, t-1]
                raw = a['weights'][branch, j, t]
                if mode == 'net':
                    check(x, a['inputs'][branch, t-1])
                mse = exams(raw, int(record[6]), panels)
                row[11:15] = [*mse, p.loss(panels[law]), q.loss(panels[law])]
                check(mse[law], row[14 if row[2] else 13])
                mx = np.maximum(mx, [check(packed(state.model), raw),
                                     check(mse, record[11:13]), check(row, record)])
            push(history, obs)
    return mx


def main(folder):
    assert not (set(ARCHIVE) & set(TEST) or set(TRAIN) & (set(TEST) | set(ARCHIVE)))
    print('Life-H14 independent audit: pinned D0 environment, growth and gradient')
    d0, count = load_d0()
    print('Life 0.2 SHA-256 files', count, 'including the 48 raw archives')
    names = verify(HERE / 'FIRST.sha256', FIRST, folder)
    assert names == {f'fork_{j}_{i:02}.npz' for j in range(3) for i in range(16)} | {
        'controller.npz', 'lines.csv', 'summary.json'}
    print('FIRST.sha256 files matched', len(names),
          '(content comparison only, not a pre-run code commitment)')
    meta = json.loads((folder / 'summary.json').read_text())
    assert meta['modes'] == NAMES and meta['columns'] == COLS and not meta['smoke']
    check(meta['price'], PRICE, 1e-23)
    rows = training(d0)
    predict = refit(arrayfile(folder / 'controller.npz'), rows)
    print('training rows replayed, augmented least-squares fit OK', len(rows))
    print('training rows with observations repeated from warmup',
          int(((rows[:, 2] == 0) & (rows[:, 3] <= 12)).sum()))
    print('held-out continuation seeds distinct from warmup and training, exams 20/21, labels 70')
    mx = np.zeros(3)
    for series in range(3):
        for line in range(16):
            raw = arrayfile(folder / f'fork_{series}_{line:02}.npz')
            mx = np.maximum(mx, fork(d0, raw, series, line, predict))
        print('series', series, 'all 16 pairs verified')
    print('48 pairs, 480 starts, 9600 transitions (including shadow evaluation when eligible)')
    print('19200 RNN exam MSE values verified from tensors using a separate forward pass')
    print('max abs errors weights / exam / complete record:', *(float(x) for x in mx))
    print('PASS: event and fit reproduction, atol=1e-12. Aggregate tests outside this audit.')


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Run without -O')
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path, nargs='?', default=HERE / 'results')
    main(parser.parse_args().folder)
