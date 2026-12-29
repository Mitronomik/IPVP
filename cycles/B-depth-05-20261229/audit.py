"""Independent NumPy replay of the exams, allocations, statistics and pass decisions."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / 'results'
PRE = HERE.parent / 'B-depth-01-20261229'
FOUR = HERE.parent / 'B-depth-04-20261229'
if not PRE.exists():
    PRE = HERE.parent / 'depth'
if not FOUR.exists():
    FOUR = HERE.parent / 'depth4'
T = (.005, .030, .080)
COST = np.array([0, 1, 1, 2], np.int8)
eq = np.testing.assert_array_equal


def old_weights(folder, key, digest):
    path = folder / 'results' / f'line{key}.npz'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == str(digest)
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k].astype(float) for k in data if k.startswith(('model_', 'core.'))}


def network(data, which, features):
    h = np.tanh(features @ data[which+'_0.weight'].T + data[which+'_0.bias'])
    return h @ data[which+'_2.weight'].T + data[which+'_2.bias']


def panel(seed, z, name, n, stage, core, old):
    def get(key):
        return z[name+'_'+key]
    x, size, fresh = get('x'), get('offer'), get('fresh')
    assert x.shape == (n, 11) and fresh.shape == (n, 3) and np.isin(fresh, [-1, 1]).all()
    assert np.isin(size, [1, 3]).all() and np.isin(x[:, 8:], [-1, 1]).all()
    assert np.isin(x[:, :4], [0, 1, 3, 7] if name == 'base' else [0, 2, 4, 6]).all()
    assert (abs(x[:, 4:8]) <= x[:, :4]).all()
    assert ((x[:, 4:8]-x[:, :4]) % 2 == 0).all()
    w = core['core.cell.weight']
    h = core['core.head.weight'][0]

    def read(raw):
        return 1/(1+np.exp(-np.tanh(raw) @ h))

    source = x[:, 4, None] * w[:, 0]/3
    neighbor = (np.tanh(x[:, 5, None] * w[:, 0]/3) * x[:, 8, None]) @ w[:, 1:].T
    added = np.where(size == 1, fresh[:, 0], fresh.sum(1))[:, None] * w[:, 0]/3
    # Both decisions depend exclusively on the accessible prefix at the time.
    p0 = read(source)
    raw = np.column_stack((abs(x[:, :8])/7, 2*abs(p0-.5), size/3))
    previous = network(old, 'model', raw)
    actions = get('choices')
    assert actions.shape == (n, 3, 8)
    for j, t in enumerate(T):
        f = np.column_stack((raw, np.full(n, t*10)))
        g = network(z, 'first', f)
        proposal = 1+g.argmax(1)
        pay = g.max(1) > 0
        eq(proposal, get('proposal')[:, j])
        obs = read(source + np.where(proposal[:, None] == 1, neighbor, added))
        g2 = np.column_stack((f, proposal == 2, 2*abs(obs-.5), abs(obs-p0)))
        again = network(z, 'second', g2).ravel() > 0
        forced = np.where(again, 3, proposal)
        earlier = np.where(previous.max(1) > t, previous.argmax(1)+1, 0)
        limit, k, l, c, i = z['params'][j]
        a = np.where(abs(p0-.5) <= limit, 1+(abs(x[:, 5]) < np.where(size == 1, k, l)), 0)
        eq(a, get('rule_start')[:, j])
        observed = read(source + np.where(a[:, None] == 1, neighbor, added))
        rule = np.where((a > 0) & (abs(observed-.5) <= np.where(a == 1, c, i)), 3, a)
        eq(np.column_stack((pay*forced, forced, pay*3, pay*proposal, pay*0,
                            actions[:, 1, 0], earlier, rule)), actions[:, j, :])

    # Introduce the label only after checking actions and the potential forecasts.
    p = get('p').astype(float)
    expected = np.column_stack((p0, read(source+neighbor), read(source+added), read(source+added+neighbor)))
    np.testing.assert_allclose(p, expected, rtol=0, atol=2e-6)
    y = get('y')
    assert y.shape == (n,) and np.isin(y, [0, 1]).all()
    utility = .24 - (p-y[:, None])**2
    rows = np.arange(n)
    reward = np.empty_like(actions, dtype=float)
    for j, t in enumerate(T):
        u = utility - t*COST
        reward[:, j, :] = u[rows[:, None], actions[:, j, :]]
        stream = np.random.default_rng([seed, stage*10+j])
        count = COST[actions[:, j, 0]]
        sha = hashlib.sha256()
        for mean in get('random')[j]:
            shuffled = stream.permutation(count)
            sha.update(shuffled.tobytes())
            a = np.select([shuffled == 2, shuffled == 1], [3, get('proposal')[:, j]])
            eq(np.bincount(count, minlength=3), np.bincount(COST[a], minlength=3))
            assert abs(u[rows, a].mean()-mean) < 1e-12
        assert get('random_digest')[j] == sha.hexdigest()

    path = actions[:, :, 0]
    net = reward[:, :, 0]
    paid = COST[path]
    record = dict(seed=seed, panel=name, n=n, net=net.mean(), mean_paid=paid.mean(),
                  vs_random=net.mean()-get('random').mean())
    for col, arm in enumerate(('force_first', 'force_second', 'one', 'O', 'blind', 'old', 'rule'), 1):
        gap = net-reward[:, :, col]
        record['vs_'+arm] = gap[:, ::2].mean() if col == 5 else gap.mean()
    for j, tag in enumerate(('low', 'mid', 'high')):
        record['O_'+tag] = (path[:, j] == 0).mean()
        record['paid_'+tag] = paid[:, j].mean()
        record['net_'+tag] = net[:, j].mean()
    record['O_rise'] = record['O_high'] - record['O_low']
    record['paid_drop'] = record['paid_low'] - record['paid_high']
    counts = np.bincount(path.ravel(), minlength=4)
    for j, tag in enumerate(('O', 'C', 'I', 'both')):
        record['n_'+tag] = int(counts[j])
        if j in (1, 2):
            r, t = np.where(path == j)
            diff = utility[r, j] - utility[r, 3] + np.array(T)[t]
            record['stop_after_'+tag] = diff.mean() if len(diff) else None
    work = (11+2)*24 + (14+1)*24*(1-counts[0]/(n*3))
    record['charged_vs_rule'] = record['vs_rule'] - work*.01/288
    record['charged_vs_old'] = record['vs_old'] - (work-192)*.01/288
    limits = dict(O_rise=.10, paid_drop=.25, vs_force_first=.002, vs_force_second=.002,
                  vs_blind=.002, vs_random=.005, vs_O=.010)
    record['passed'] = int(min(counts) >= 200 and
                           all(record[k] >= v for k, v in limits.items()) and
                           all(record[k] > 0 for k in ('stop_after_C', 'stop_after_I')))
    return record


def check(seed, small=False):
    with np.load(DATA / f'line{seed}.npz', allow_pickle=False) as data:
        z = dict(data)
    key = 41001 if small else seed-4000
    assert z['key'] == key and z['seed'] == seed
    eq(z['tariffs'], T)
    for i, stage in enumerate(('second', 'first'), 1):
        r = np.random.default_rng([seed, i+20])
        eq(z[stage+'_action'], r.integers(1, 3, size=1024 if small else 65536, dtype=np.int8))
    core = old_weights(PRE, key, z['core_digest'])
    old = old_weights(FOUR, key+3000, z['old_digest'])
    return [panel(seed, z, name, 256 if small else n, stage, core, old)
            for name, n, stage in [('base', 4096, 11), ('new', 2048, 12)]]


def main():
    assert __debug__
    with (DATA/'lines.csv').open() as f:
        rows = list(csv.DictReader(f))
    expected = []
    for seed in range(45001, 45014):
        expected.extend(check(seed))
        print(seed, 'forecasts, decisions, training actions and matched budget OK')
    assert len(rows) == len(expected) == 26
    for obs, ref in zip(rows, expected):
        assert set(obs) == set(ref)
        for k, v in ref.items():
            if k == 'panel':
                assert v == obs[k]
            elif v is None:
                assert obs[k] == ''
            else:
                assert abs(float(obs[k])-v) < 1e-10
    summary = json.loads((DATA/'summary.json').read_text())
    for name in ('base', 'new'):
        group = [r for r in expected if r['panel'] == name]
        tbl = summary['panels'][name]
        estimates = tbl['estimates']
        assert set(estimates) == set(group[0])-{'panel', 'n', 'seed', 'passed'}
        for k, value in estimates.items():
            values = [r[k] for r in group]
            if None in values:
                assert value is None
            else:
                m = np.mean(values)
                h = 2.178813*np.std(values, ddof=1)/np.sqrt(13)
                np.testing.assert_allclose(value, [m, m-h, m+h], rtol=0, atol=1e-10)
        num = sum(r['passed'] for r in group)
        assert num == tbl['passing']
        ok = num >= 10 and all(estimates[k] is not None and estimates[k][1] > 0 for k in
                              ('vs_force_first', 'vs_force_second', 'vs_random', 'vs_O',
                               'vs_blind', 'stop_after_C', 'stop_after_I'))
        assert ok == tbl['meets_criteria']
        if name == 'base':
            assert summary['primary'] == ok
            assert summary['beats_both'] == (ok and estimates['charged_vs_rule'][1] > 0 and
                                             estimates['charged_vs_old'][1] > 0)
    print(sum(r['n'] for r in expected), 'snapshots at 3 tariffs, 4992 permutations, 26 rows and decisions OK')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    main()
