"""Frozen decisions and diagnostics for the paired search comparison."""
import json
import numpy as np
from routing import rng, DIM, WIDTH
from world20 import KINDS

NAMES = ('R', 'J', 'S', 'gate', 'shuffled', 'frequency', 'oracle')
EXTRA = 24 * (15*32 + 32)
GATE = DIM * WIDTH + (DIM + WIDTH + 1) * 3


def pairs(laws):
    return [tuple(sorted(v.split('+'))) for v in laws if '+' in v]


def overlap(z, i):
    a, b, e = z['books'][i]
    used = set(pairs(z['laws0'][i])) | set(pairs(z['laws1'][i]))
    hold = pairs(z['laws2'][i])
    return dict(common_words=len((set(a) | set(b)) & set(e)),
                reused_pair_tasks=sum(p in used for p in hold))


def payoff(z):
    kind = z['kind2']
    x, y = np.indices(kind.shape)
    m = np.stack([np.full_like(kind, i) for i in range(3)] +
                 [z['chosen'][:, :, 0], z['chosen'][:, :, 1], z['frequency'],
                  z['mse'].argmin(2)], axis=-1)
    result = {k: z[k][x[..., None], y[..., None], m]
              for k in ('mse', 'both', 'strict', 'cost', 'modules')}
    result['route'] = m
    ids = np.sort(z['ids'], axis=-1)
    result['changed'] = (ids[x[..., None], y[..., None], m] != ids[:, :, :1]).any(-1)
    return result


def describe(s, z):
    kind = z['kind2']
    n = len(kind)
    assert np.array_equal(np.sort(z['chosen'][:, :, 0], 1), np.sort(z['frequency'], 1))
    records = payoff(z)
    out = {'overlap': [overlap(z, i) for i in range(n)],
           'prefixes_mean': float(z['prefixes'].mean()),
           'pairwise_macs_extra_vs_R': dict(J=EXTRA, S=EXTRA, gate=EXTRA + GATE),
           'training_graph_checks': dict(J=120*36, gate=120*61*3)}
    cases = {}
    for j, name in enumerate((*KINDS, 'all')):
        mask = kind == j if name != 'all' else kind >= 0
        assert np.all(mask.sum(1) == (24, 24, 12, 12, 72)[j])
        panel = {}
        for i, method in enumerate(NAMES):
            def obs(k):
                return records[k][:, :, i][mask]
            panel[method] = dict(
                mse=float(obs('mse').mean()), strict=int(obs('strict').sum()),
                both=int(obs('both').sum()), mean_cost=float(obs('cost').mean()),
                mean_modules=float(obs('modules').mean()), changed=int(obs('changed').sum()),
                routes=np.bincount(obs('route'), minlength=3).tolist())
        cases[name] = panel
    out['cases'] = cases
    means = records['mse'][kind == 1].reshape(n, 24, len(NAMES)).mean(axis=1)
    out['pair_mse_by_life'] = {name: v.tolist() for name, v in zip(NAMES, means.T)}
    idx = rng(s, 706).integers(n, size=(5000, n))
    contrasts = {}
    for i, name in enumerate(NAMES):
        if name in ('gate', 'oracle'):
            continue
        diff = means[:, i] - means[:, 3]
        low, high = np.quantile(diff[idx].mean(1), [.025, .975])
        contrasts[name] = dict(
            gain=float(diff.mean()), relative=float(diff.mean() / means[:, i].mean()),
            low=float(low), high=float(high))
    out['gains'] = contrasts
    checks = {
        'improve_R': contrasts['R']['relative'] >= .05 and contrasts['R']['low'] > 0,
        'specialize': all(c['low'] > 0 for c in contrasts.values()),
        'usage': sorted(cases['pair']['gate']['routes'])[1] >= 0.1 * n * 24,
        'cost': cases['all']['gate']['mean_cost'] <= 1.05 * cases['all']['R']['mean_cost'],
    }
    for k in ('single', 'absent', 'noise'):
        checks[k] = cases[k]['gate']['mse'] <= 1.05 * cases[k]['R']['mse']
    out.update(checks=checks, passed=all(checks.values()))
    return out


def summarize(folder, series, verify):
    stats = {}
    for s in series:
        with np.load(folder / f'{s}.npz', allow_pickle=False) as f:
            stats[str(s)] = describe(s, dict(f))
    full = all(r['passed'] for r in stats.values())
    result = dict(series=stats, all_passed=full)
    data = json.dumps(result, indent=2, allow_nan=False) + '\n'
    path = folder / 'summary.json'
    if verify:
        assert data == path.read_text()
    else:
        path.write_text(data)
    print('All series met all criteria:', full)
