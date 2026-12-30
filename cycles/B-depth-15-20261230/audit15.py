"""Independent check of B-depth-15. Rebuild from Life arrays without importing the selector."""
import csv
import hashlib
import itertools
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import t


def check(x, y, tol=1e-11):
    np.testing.assert_allclose(x, y, rtol=0, atol=tol, equal_nan=False)


def same(x, y):
    np.testing.assert_array_equal(x, y)


def load(path):
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def cost(d, h, p):
    # Rebuild the invoice by subtracting the base surcharge first.
    err = d['current'][..., :h].sum(-1)*.8 + d['old'][..., :h].sum(-1)*.2
    work = d['mac'][..., :h].sum(-1).astype(float) + 10_000.
    work[..., 2] -= 160_000*h
    assert (work >= 0).all()
    work[..., 2] += 160_000*p*h
    return (err + work / 2_000_000_000.) / h


def refit(train, test, model):
    x = train['x'].reshape(480, 14)
    mean = x.mean(axis=0)
    scale = np.maximum(1e-9, np.std(x, axis=0))
    hid = np.random.default_rng(56015001).standard_normal((14, 32)) / np.sqrt(14.)
    check(mean, model['center'])
    check(scale, model['scale'])
    check(hid, model['hidden'])

    def project(z):
        f = np.tanh(np.dot((z-mean)/scale, hid))
        return np.column_stack((f, np.ones(len(f))))
    design = np.vstack((project(x), np.sqrt(10)*np.eye(32, 33)))
    goals = []
    for h in (1, 6):
        v = cost(train, h, 1)
        goals.append((v[..., 1:]-v[..., 0:1]).reshape(480, 3))
    coef = np.linalg.lstsq(design, np.vstack((np.hstack(goals), np.zeros((32, 6)))), rcond=None)[0]
    check(coef, np.vstack((model['coef'], model['bias'])))
    return (project(test['x'].reshape(240, 14)) @ coef).reshape(48, 5, 2, 3)


def compare_family(family, values):
    raw = {}
    for key, row in family.items():
        g = values[key]
        m = float(sum(g)/48)
        hw = 0.
        p = float(m == 0.)
        if np.ptp(g):
            se = float(np.sqrt(sum((v-m)**2 for v in g)/(47*48)))
            hw = t.isf(.025, 47)*se
            p = 2*t.cdf(-abs(m)/se, 47)
        check([m, m-hw, m+hw, p], [row[k] for k in ('mean', 'low', 'high', 'p')])
        same(sum(v > 0 for v in g), row['positive'])
        raw[key] = p
    order = sorted(raw, key=raw.get)
    running = np.maximum.accumulate(np.array([raw[k] for k in order])*np.arange(len(order), 0, -1))
    for k, adj in zip(order, np.minimum(running, 1)):
        check(adj, family[k]['holm'])
        same((adj<=.05) and (family[k]['low']>0), family[k]['passed'])
    return all(r['passed'] for r in family.values())


def audit(root, out):
    life, output = Path(root), Path(out)
    if not __debug__:
        raise RuntimeError('Assertions required')
    source = [load(life/(k+'.npz')) for k in ('train', 'test')]
    train, test = source
    model, choices, results = [load(output/(k+'.npz')) for k in ('model', 'choices', 'outcomes')]
    report = json.loads((output/'summary.json').read_text())
    for name, pack in zip(('train', 'test'), source):
        for key in ('x', 'old', 'current', 'mac', 'seeds'):
            assert report['input_digests'][name][key] == hashlib.sha256(pack[key].tobytes()).hexdigest()
    assert set(train['seeds'][:, 0]).isdisjoint(test['seeds'][:, 0])
    same(choices['x'], test['x'])
    same(choices['seeds'], test['seeds'])
    same(choices['x'][:, 1], choices['x'][:, 4])
    same(choices['pick'][:, 1], choices['pick'][:, 4])
    pred = refit(train, test, model)
    check(pred, choices['pred'][..., 1:])
    same(choices['pred'][..., 0], 0.)
    horizons, prices = [1, 6], [.1, 1., 16.]
    same(horizons, report['horizons'])
    same(prices, report['prices'])
    actions = ['learn','memory','experience','grow']
    contexts = ['000-0','111-1','110-0','001-1','111-0']
    assert actions == report['actions'] and contexts == report['contexts']
    truth = np.empty((48, 5, 3, 2, 4))
    simple = np.empty((3, 2), int)
    for j, p in enumerate(prices):
        for k, h in enumerate(horizons):
            simple[j,k] = cost(train, h, p).reshape(-1,4).sum(0).argmin()
            truth[:, :, j, k] = cost(test, h, p)
    same(simple, model['simple'])
    check(truth, results['truth'])
    pick = np.empty((48, 5, 3, 2), int)
    alt = np.empty((48, 5, 2), int)
    oracle = np.empty(pick.shape)
    for ix in np.ndindex(pick.shape):
        i, c, j, k = ix
        m, e, g = pred[i,c,k]
        pay = e + 8e-5*(prices[j]-1)
        a = [0., m, pay, g]
        pick[ix] = a.index(min(a))
        alt[i,c,k] = min((0,1,3), key=a.__getitem__)
        z = truth[ix]
        oracle[ix] = min(z[0], z[1], z[3]) - z[2]
    same(pick, choices['pick'])
    same(alt, choices['alt'])
    check(oracle, results['oracle'])
    same(np.any(np.diff((pick==2).astype(int), axis=2)>0),False)
    policies = ('net','blocked','simple','nominal','short','long','grow','rule14','permuted')
    costs = {k: np.empty(pick.shape) for k in policies}
    mixed = 0
    mixed_id = set()
    for i, j, k in np.ndindex(48, 3, 2):
        buys = int((pick[i,:,j,k] == 2).sum())
        if 0 < buys < 5:
            mixed += 1
            mixed_id.add(i)
        masks = list(itertools.combinations(range(5), buys))
        for c in range(5):
            ix = i, c, j, k
            z, fallback = truth[ix], alt[i,c,k]
            actions0 = [pick[ix], fallback, simple[j,k], pick[i,c,1,k], pick[i,c,j,0],
                        pick[i,c,j,1], 3, 2 if not j and not k else fallback]
            for key, choice in zip(policies[:-1], actions0, strict=True):
                costs[key][ix] = z[choice]
            costs['permuted'][ix] = sum(z[2 if c in mask else fallback] for mask in masks)/len(masks)
    for key, v in costs.items():
        check(v, results[key])
    gains = {k: v-costs['net'] for k, v in costs.items() if k != 'net'}
    with (output/'lines.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows)==48
    for i, row in enumerate(rows):
        same([int(row[k]) for k in ('source','line','stream')], test['seeds'][i])
        for key, v in gains.items():
            check(float(row[key]), v[i].mean())
    with (output/'panels.csv').open() as f:
        panels = list(csv.DictReader(f))
    assert len(panels)==36
    for row,(j,k,w) in zip(panels, np.ndindex(3,2,6), strict=True):
        assert row['context']==(contexts+['all'])[w]
        same([float(row['price']),int(row['horizon'])], [prices[j], horizons[k]])
        idx = (slice(None),w if w<5 else slice(None),j,k)
        choices0, o = pick[idx], oracle[idx]
        same(int(row['n']), choices0.size)
        check(float(row['net']), costs['net'][idx].mean())
        check(float(row['regret']), (costs['net'][idx]-truth[idx].min(-1)).mean())
        same([int(row[a]) for a in actions], np.bincount(choices0.ravel(), minlength=4))
        for name, mask in [('good',(choices0==2)&(o>1e-10)), ('bad',(choices0==2)&(o < -1e-10)),
                           ('optimal_E',o>1e-10), ('missed',(choices0!=2)&(o>1e-10))]:
            same(int(row[name]), mask.sum())
        for key, v in gains.items():
            check(float(row['gain_'+key]), v[idx].mean())
    favourable = (oracle[:,:,0] > 1e-10) & (oracle[:,:,2] < -1e-10)
    can = int(favourable.sum())
    n = sum(bool(a.any()) for a in favourable)
    ok = int((favourable & (pick[:,:,0]==2) & (pick[:,:,2]!=2)).sum())
    enough = n>=20 and 2*ok>can and len(mixed_id)>=12
    assert report['coverage']==dict(possible=can, correct=ok, possible_lines=n,
                                    mixed=mixed, mixed_lines=len(mixed_id), covered=enough)
    for j, p in enumerate(prices):
        matrix = np.zeros((4,4),int)
        for a,b in pick[:,:,j].reshape(-1,2):
            matrix[a,b] += 1
        same(matrix, report['short_to_long'][str(p)])
    old = test['old']
    new = np.mean([old[i,c,pick[i,c,1,1]].mean() for i,c in np.ndindex(48,5)])
    baseline = old[:,:,0].mean()
    check([new, baseline],[report['old']['net'], report['old']['learn']])
    safe = new <= 1.05*baseline
    same(safe, report['old']['guard'])
    scores = {k: v.reshape(48,30).mean(1) for k,v in gains.items()}
    f = report['families']
    assert set(f['main']) == {'blocked','simple','permuted'}
    assert set(f['practical']) == {'nominal','short','long','grow','rule14'}
    a, b = [compare_family(f[k], scores) for k in ('main','practical')]
    same(report['primary'], a and enough)
    same(report['practical'], a and b and enough and safe and scores['simple'].mean()>=1.e-4)
    print('Inputs, observations and first-layer weights verified')
    print('Augmented least squares fit, max abs forecast diff:',float(abs(pred-choices['pred'][...,1:]).max()))
    print('1440 decisions and 5760 losses verified, including all equal-prefix pairs')
    print('288 within-line groups checked by exhaustive subset enumeration')
    print('48 line rows and 36 panel rows, coverage, transitions, safety and 8 contrasts verified')
    print('PASS')
    return True


if __name__ == '__main__':
    audit(*map(Path,sys.argv[1:]))
