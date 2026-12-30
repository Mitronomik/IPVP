"""Paired prices of new data on Life-H15. The selector only sees x and the tariff."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.stats import t


PRICES = np.array([.1, 1., 16.])
HORIZONS = (1, 6)
ACTIONS = ('learn', 'memory', 'experience', 'grow')
CONTEXTS = ('000-0', '111-1', '110-0', '001-1', '111-0')
FEE = 160000 * 5.e-10
OFFSET = np.zeros((3, 1, 4))
OFFSET[:, 0, 2] = FEE * (PRICES-1)
EPS = 1.e-10
SEED = 56015001
FAMILIES = {'main': ('blocked', 'simple', 'permuted'),
            'practical': ('nominal', 'short', 'long', 'grow', 'rule14')}


def read(path, n):
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in ('x', 'seeds', 'current', 'old', 'mac')}
    assert d['x'].shape == (n, 5, 14) and d['seeds'].shape == (n, 3)
    assert np.unique(d['seeds'][:, :2], axis=0).shape[0] == n
    assert all(np.isfinite(v).all() for v in d.values())
    for k in ('current', 'old', 'mac'):
        assert d[k].shape == (n, 5, 4, 6) and np.all(d[k] >= 0)
    assert np.all(d['mac'][:, :, 2] >= 160000)
    np.testing.assert_array_equal(d['x'][:, 1], d['x'][:, 4])
    if n == 48:
        np.testing.assert_array_equal(d['seeds'][:, 0], np.repeat(np.arange(2026122902, 2026122905), 16))
        np.testing.assert_array_equal(d['seeds'][:, 1], np.tile(np.arange(16), 3))
    return d


def base(d):
    period = .8*d['current'] + .2*d['old'] + 5.e-10*d['mac']
    return np.stack([period[..., :h].mean(-1) + 5.e-6/h for h in HORIZONS], axis=2)


def fit(x, losses):
    flat = x.reshape(-1, 14)
    center = flat.mean(0)
    scale = np.maximum(flat.std(0), 1.e-9)
    hidden = np.random.default_rng(SEED).normal(0, 1/np.sqrt(14), (14, 32))
    features = np.tanh(((flat-center)/scale) @ hidden)
    targets = (losses[..., 1:] - losses[..., :1]).reshape(-1, 6)
    mean = features.mean(0)
    z = features-mean
    coef = np.linalg.solve(z.T @ z + 10*np.eye(32), z.T @ (targets-targets.mean(0)))
    bias = targets.mean(0) - mean @ coef
    return dict(center=center, scale=scale, hidden=hidden, coef=coef, bias=bias,
                simple=np.argmin(losses.mean((0, 1))[None] + OFFSET, axis=-1))


def forecast(model, x):
    inputs = (x.reshape(-1, 14)-model['center'])/model['scale']
    z = np.tanh(inputs @ model['hidden'])
    out = (z @ model['coef'] + model['bias']).reshape(x.shape[:-1]+(2, 3))
    return np.concatenate([np.zeros_like(out[..., :1]), out], axis=-1)


def choices(pred):
    best = pred.copy()
    best[..., 2] = np.inf
    alt = best.argmin(-1)
    pick = (pred[:, :, None] + OFFSET).argmin(-1)
    assert np.all(np.diff((pick == 2).astype(int), axis=2) <= 0)
    assert np.all((pick == 2) | (pick == alt[:, :, None]))
    return alt, pick


def at(matrix, action):
    ix = np.broadcast_to(action, matrix.shape[:-1])
    return np.take_along_axis(matrix, ix[..., None], axis=-1)[..., 0]


def comparisons(truth, alt, pick, simple):
    bought = pick == 2
    fallback = at(truth, alt[:, :, None])
    profit = fallback - truth[..., 2]
    assigned = bought.mean(axis=1, keepdims=True)
    shuffled = fallback - assigned*profit
    rule = (PRICES[:, None] < 1.) & (np.array(HORIZONS) == 1)
    losses = dict(net=at(truth, pick), blocked=fallback, simple=at(truth, simple),
                  permuted=shuffled, nominal=at(truth, pick[:, :, 1:2]),
                  short=at(truth, pick[..., :1]), long=at(truth, pick[..., 1:]),
                  grow=truth[..., 3], rule14=np.where(rule, truth[..., 2], fallback))
    gains = {k: v-losses['net'] for k, v in losses.items() if k != 'net'}
    np.testing.assert_allclose(gains['blocked'], bought*profit, atol=1.e-13, rtol=0)
    np.testing.assert_allclose(gains['permuted'], (bought-assigned)*profit, atol=1.e-13, rtol=0)
    oracle = truth[..., [0, 1, 3]].min(-1) - truth[..., 2]
    return losses, gains, oracle


def count(a):
    return int(np.count_nonzero(a))


def coverage(oracle, pick):
    bought = pick == 2
    can = (oracle[:, :, 2] < -EPS) & (oracle[:, :, 0] > EPS)
    ok = can & (~bought[:, :, 2]) & bought[:, :, 0]
    mixed = bought.any(1) & ~bought.all(1)
    n = count(can.any((1, 2)))
    m = count(mixed.any((1, 2)))
    return dict(possible=count(can), correct=count(ok), possible_lines=n,
                mixed=count(mixed), mixed_lines=m,
                covered=n >= 20 and m >= 12 and 2*count(ok) > count(can))


def interval(x):
    assert x.shape == (48,) and np.all(np.isfinite(x))
    mean = float(x.mean())
    se = float(x.std(ddof=1)/np.sqrt(48)) if np.ptp(x) else 0.
    half = float(t.ppf(.975, 47)*se)
    p = float(2*t.sf(abs(mean)/se, 47)) if se else float(mean == 0.)
    return dict(mean=mean, low=mean-half, high=mean+half, positive=count(x>0), p=p)


def holm(rows):
    order = sorted(rows, key=lambda k: rows[k]['p'])
    largest = 0.
    for i, k in enumerate(order):
        row = rows[k]
        largest = max(largest, min(1., (len(rows)-i)*row['p']))
        row.update(holm=largest, passed=largest <= .05 and row['low'] > 0)
    return rows


def summary(gains, oracle, pick, old):
    families = {label: holm({k: interval(gains[k].mean((1, 2, 3))) for k in keys})
                for label, keys in FAMILIES.items()}
    checks = coverage(oracle, pick)
    old_loss = old.mean(-1)
    chosen = float(at(old_loss, pick[:, :, 1, 1]).mean())
    current = float(old_loss[..., 0].mean())
    guard = chosen <= 1.05*current
    main = checks['covered'] and all(row['passed'] for row in families['main'].values())
    practical = main and guard and families['main']['simple']['mean'] >= .0001 and all(
        row['passed'] for row in families['practical'].values())
    transitions = {}
    for j, p in enumerate(PRICES):
        a, b = pick[:, :, j, 0].ravel(), pick[:, :, j, 1].ravel()
        transitions[str(p)] = np.bincount(4*a+b, minlength=16).reshape(4, 4).tolist()
    return dict(primary=main, practical=practical, families=families, coverage=checks,
                old=dict(net=chosen, learn=current, guard=guard),
                actions=ACTIONS, prices=PRICES.tolist(), horizons=HORIZONS,
                contexts=CONTEXTS, short_to_long=transitions)


def panels(truth, oracle, pick, gains):
    for j, p in enumerate(PRICES):
        for k, h in enumerate(HORIZONS):
            for i, label in enumerate((*CONTEXTS, 'all')):
                ix = np.s_[:, i:i+1, j, k] if i < 5 else np.s_[:, :, j, k]
                action = pick[ix]
                net = at(truth[ix], action)
                a = oracle[ix]
                row = dict(price=p, horizon=h, context=label, n=action.size,
                           net=float(net.mean()), regret=float((net-truth[ix].min(-1)).mean()),
                           **{name: count(action==m) for m, name in enumerate(ACTIONS)})
                row.update(optimal_E=count(a>EPS), good=count((action==2)&(a>EPS)),
                           bad=count((action==2)&(a < -EPS)), missed=count((action!=2)&(a>EPS)))
                for key, g in gains.items():
                    row['gain_'+key] = float(g[ix].mean())
                yield row


def table(path, rows):
    rows = list(rows)
    with path.open('x', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def run(root, out):
    if not __debug__:
        raise RuntimeError('Assertions required')
    out.mkdir(exist_ok=False)
    train = read(root/'train.npz', 96)
    model = fit(train['x'], base(train))
    np.savez_compressed(out/'model.npz', **model)
    test = read(root/'test.npz', 48)
    assert not np.intersect1d(train['seeds'][:, 0], test['seeds'][:, 0]).size
    pred = forecast(model, test['x'])
    np.testing.assert_array_equal(pred[:, 1], pred[:, 4])
    alt, pick = choices(pred)
    np.savez_compressed(out/'choices.npz', x=test['x'], seeds=test['seeds'],
                        pred=pred, alt=alt, pick=pick)
    truth = base(test)[:, :, None] + OFFSET
    losses, gains, oracle = comparisons(truth, alt, pick, model['simple'])
    np.savez_compressed(out/'outcomes.npz', truth=truth, oracle=oracle, **losses)
    report = summary(gains, oracle, pick, test['old'])
    report['input_digests'] = {name: {k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in data.items()}
                               for name, data in [('train', train), ('test', test)]}
    table(out/'panels.csv', panels(truth, oracle, pick, gains))
    table(out/'lines.csv', (dict(source=int(s), line=int(line), stream=int(stream),
                                 **{k: float(g[i].mean()) for k, g in gains.items()})
                           for i, (s, line, stream) in enumerate(test['seeds'])))
    (out/'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print('B-depth-15', report['primary'], report['practical'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('life_results', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    run(args.life_results, args.output)
