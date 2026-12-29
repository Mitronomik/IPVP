"""Independent scoring of fifth-round evaluation records, without training code."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from baselines import both


def t13(values):
    if any(v is None for v in values):
        return None
    v = np.asarray(values, float)
    assert v.shape == (13,) and np.all(np.isfinite(v))
    m, h = v.mean(), 2.178813 * v.std(ddof=1) / np.sqrt(13)
    return dict(mean=m, low=m-h, high=m+h)


def estimates(rows):
    assert len(rows) == 13 and all(r.keys() == rows[0].keys() for r in rows)
    return {k: t13([r[k] for r in rows]) for k in rows[0]}


def temporal(root, save=None):
    rows, lines, logs, paid_total = [], [], {}, 0
    for seed in range(850501, 850514):
        with np.load(root/f'events_{seed}.npz', allow_pickle=False) as z:
            L, truth, I, C = [z[k] for k in ('L', 'phase', 'I', 'C')]
            buy = z['buy'].astype(bool)
            start, onset, recorded = z['start'], z['S'], z['action']
        assert buy.shape == (48, 192) and np.all((onset >= 80) & (onset <= 112))
        assert np.all((recorded >= 0) == buy)
        paid_total += int(buy.sum())
        a, b, good = I == truth, C == truth, L == truth
        assert np.array_equal(a.reshape(6, 8, 192).sum(1), b.reshape(6, 8, 192).sum(1))
        dt = np.arange(192)[None, :] - onset[:, None]
        before = (dt >= -48) & (dt < 0)
        early = (dt >= 0) & (dt < 16)
        late = np.broadcast_to(np.arange(192) >= 144, buy.shape)
        np.testing.assert_array_equal(recorded[0][:, dt < 0], recorded[1][:, dt < 0])
        r = dict(rate=buy.mean(), all_accuracy_I=a.mean(), all_accuracy_C=b.mean(),
                 paid_accuracy_I=a[buy].mean(), paid_accuracy_C=b[buy].mean(),
                 paid_repair_I=a[buy & ~good].mean(), paid_repair_C=b[buy & ~good].mean(),
                 keep=good.mean())
        arms = []
        for j, prefix in enumerate(('stable_', 'change_')):
            role = start[:, None] ^ ((dt >= 0) & bool(j))
            rules = both(seed, buy, role, I, C, L, truth)
            arms.append(rules)
            values = {}
            for name, act in zip(('net','empty','swapped','success','disagree'),
                                 [*recorded[j], *rules]):
                assert np.array_equal(act >= 0, buy)
                hit = np.where(act == role, a, b)
                score = np.where(buy, hit, good) - .15*buy
                values[name] = score.mean()
                r[prefix+name+'_reward'] = values[name]
                for label, group in [('before', before), ('early', early), ('late', late)]:
                    r[prefix+name+'_'+label] = (act == role)[buy & group].mean()
            fair = np.where(buy, .5*(a.astype(float)+b), good) - .15*buy
            informed = np.where(buy, a, good) - .15*buy
            r[prefix+'gain'] = values['net'] - fair.mean()
            r[prefix+'informed_advantage'] = informed.mean() - values['net']
            r[prefix+'recovery'] = r[prefix+'net_late'] - r[prefix+'net_early']
            r[prefix+'memory'] = r[prefix+'net_late'] - r[prefix+'empty_late']
            for name in ('success', 'disagree', 'swapped', 'empty'):
                r[prefix+'vs_'+name] = values['net'] - values[name]
        np.testing.assert_array_equal(arms[0][:, dt < 0], arms[1][:, dt < 0])
        logs[str(seed)] = np.stack(arms)
        limits = dict(gain=.006, net_before=.6, net_late=.6, recovery=.15, memory=.08)
        passed = all(r['change_'+k] >= v for k, v in limits.items())
        rows.append(r)
        lines.append(dict(seed=seed, passed=passed, **r))
    if save:
        with Path(save).open('xb') as f:
            np.savez_compressed(f, **logs)
    stats = estimates(rows)
    passing = sum(r['passed'] for r in lines)
    bounds = dict(gain=0., net_before=.5, net_late=.5, recovery=0., memory=0.)
    ok = passing >= 10 and all(stats['change_'+k]['low'] > v for k, v in bounds.items())
    return dict(cases_per_world=13*48*192, paid_per_world=paid_total, passing=passing,
                primary=bool(ok), estimates=stats, lines=lines,
                rule_actions_sha256=hashlib.sha256(b''.join(a.tobytes() for a in logs.values())).hexdigest())


def depth(root, panel):
    lines, rows = [], []
    n = 4096 if panel == 'base' else 2048
    units = np.array([0, 1, 1, 2])
    prices = np.array([.005, .030, .080])
    for seed in range(45001, 45014):
        with np.load(root/f'line{seed}.npz', allow_pickle=False) as z:
            p, y = z[panel+'_p'].astype(float), z[panel+'_y']
            picks = z[panel+'_choices'].astype(int)
            budget = z[panel+'_random']
            proposal = z[panel+'_proposal']
        assert picks.shape == (n, 3, 8) and p.shape == (n, 4)
        assert np.all((0 <= picks) & (picks <= 3))
        net = picks[:, :, 0]
        q = units[net]
        assert np.all(net == np.where(q == 0, 0, picks[:, :, 1]))
        assert np.all(picks[:, :, 2] == 3*(q > 0))
        assert np.all(picks[:, :, 3] == proposal*(q > 0))
        assert np.all(picks[:, :, 5] == net[:, 1:2])
        loss = (p-y[:, None])**2
        u = .24 - loss[:, None, :] - prices[None, :, None] * units[None, None, :]
        all_scores = np.take_along_axis(u, picks, axis=2)
        value = all_scores[:, :, 0]
        r = dict(net=value.mean(), mean_paid=q.mean(),
                 vs_random=value.mean()-budget.mean(),
                 nonmonotone=(np.diff(q, axis=1) > 0).any(1).mean())
        # Exact expectation under uniform redistribution of the same quotas.
        single = np.take_along_axis(u, proposal[:, :, None].astype(int), axis=2)[:, :, 0]
        expected = ((q == 0).mean(0)*u[:, :, 0].mean(0) +
                    (q == 1).mean(0)*single.mean(0) + (q == 2).mean(0)*u[:, :, 3].mean(0))
        r['vs_exact_random'] = r['net'] - expected.mean()
        for i, key in enumerate(('force_first','force_second','one','O','blind','old','rule'), 1):
            delta = value - all_scores[:, :, i]
            r['vs_'+key] = delta[:, [0, 2]].mean() if key == 'blind' else delta.mean()
        for j, k in enumerate(('low','mid','high')):
            r['O_'+k] = (q[:, j] == 0).mean()
            r['paid_'+k] = q[:, j].mean()
            r['both_'+k] = (q[:, j] == 2).mean()
        r['O_rise'] = r['O_high'] - r['O_low']
        r['paid_drop'] = r['paid_low'] - r['paid_high']
        for k, code in [('C', 1), ('I', 2)]:
            stopped = net == code
            r['stop_after_'+k] = (value-u[:, :, 3])[stopped].mean() if stopped.any() else None
        r['controller'] = .01 * (312 + 360*(q > 0).mean()) / 288
        r['charged_vs_rule'] = r['vs_rule'] - r['controller']
        r['charged_vs_old'] = r['vs_old'] - r['controller'] + .01*192/288
        minimums = dict(O_rise=.10, paid_drop=.25, vs_force_first=.002,
                        vs_force_second=.002, vs_blind=.002, vs_random=.005, vs_O=.010)
        passed = (min(np.bincount(net.ravel(), minlength=4)) >= 200 and
                  all(r[k] >= v for k, v in minimums.items()) and
                  all((r['stop_after_'+k] or 0.) > 0 for k in ('C','I')))
        rows.append(r)
        lines.append(dict(seed=seed, passed=bool(passed), **r))
    stats = estimates(rows)
    passing = sum(r['passed'] for r in lines)
    keys = ('vs_force_first','vs_force_second','vs_random','vs_O',
            'vs_blind','stop_after_C','stop_after_I')
    primary = passing >= 10 and all(stats[k] is not None and stats[k]['low'] > 0 for k in keys)
    return dict(observations=13*n, priced_cases=13*n*3, passing=passing, primary=bool(primary),
                beats_both=bool(primary and min(stats[k]['low'] for k in
                                 ('charged_vs_rule','charged_vs_old')) > 0),
                estimates=stats, lines=lines)


def routing(root):
    fields = ('kind', 'mse', 'cost', 'decision', 'candidate', 'margin')
    cols = defaultdict(list)
    for path in sorted(root.glob('7*_*.npz')):
        with np.load(path, allow_pickle=False) as z:
            for k in fields:
                cols[k].append(z[k])
    kind, mse, cost, all_actions, alt, margin = (np.concatenate(cols[k]) for k in fields)
    assert kind.shape == (48, 4, 72)
    pairs = kind == 1
    assert np.all(pairs.sum((1, 2)) == 96)
    actions = all_actions[..., 1, :]
    picked = np.take_along_axis(mse, actions, axis=-1)
    raw_ok = [bool(picked[..., 0][kind == k].mean() <= 1.05*mse[..., 0][kind == k].mean())
              for k in range(4)]
    decisions = actions[pairs]
    candidate = alt[..., 1][pairs]
    policy, base = decisions[:, 0], decisions[:, 1]
    assert np.array_equal(policy, np.where(margin[..., 1][pairs] > .00025, candidate, base))
    switch = policy != base
    e, c = mse[pairs], cost[pairs]
    ix = np.arange(len(base))
    overhead = np.array([15062, 14662, 14860, 0, 12288, 12288, 12288, 15062, 15062])
    chosen = picked[pairs]
    bill = (np.take_along_axis(c, decisions, axis=1) + overhead)*.003/1e6
    loss = chosen + bill
    raw_gain = chosen[:, 1]-chosen[:, 0]
    tariff_delta = c[ix, candidate] - c[ix, base]
    cells = defaultdict(list)
    for i in ix:
        cells[i//96, base[i], candidate[i], tariff_delta[i]].append(i)
    movable = np.zeros(len(base), bool)
    perm = np.empty(len(base))
    optimum = np.empty(len(base))
    advantage = e[ix, base]-e[ix, candidate]
    # At equal expenditure, only assignment of the flags can alter the mean MSE.
    for cell in cells.values():
        n = len(cell)
        m = int(switch[cell].sum())
        movable[cell] = (0 < m < n)
        perm[cell] = advantage[cell].mean() * (m/n)
        optimum[cell] = np.sort(advantage[cell])[::-1][:m].sum()/n
    # perm and optimum are the per-cell mean reductions from base, spread evenly.
    rng = np.random.default_rng([7100001, 951])
    draws = rng.integers(16, size=(20000, 3, 16)) + np.arange(3)[None, :, None]*16

    def clustered(x):
        by_life = x.reshape(48, 96).mean(1)
        means = by_life.reshape(3, 16).mean(1)
        low, high = np.percentile(by_life[draws].mean((1, 2)), [2.5, 97.5])
        return dict(mean=by_life.mean(), low=low, high=high,
                    series=means.tolist(), wins=int((means > 0).sum()))

    def wins(x):
        return x['low'] > 0 and x['wins'] >= 2

    names = ('C','V','D','R','J','S','cheap','uncalibrated','no_margin')
    gains = {key: clustered(loss[:, i]-loss[:, 0]) for i, key in enumerate(names) if i}
    gains['permutation'] = clustered(raw_gain-perm)
    changeable = int((movable & switch).sum())
    effective = int((movable & switch & (abs(raw_gain) > 1e-10)).sum())
    timing = changeable >= 30 and effective >= 10 and wins(gains['permutation'])
    usable = all(raw_ok) and all(wins(gains[k]) for k in names[1:6])
    saved = bill[:, 1]-bill[:, 0]
    choices = dict(switched=int(switch.sum()), movable=changeable, moved_effective=effective,
                   improved=int((raw_gain > 1e-10).sum()), worsened=int((raw_gain < -1e-10).sum()),
                   tied_switches=int((switch & (abs(raw_gain) <= 1e-10)).sum()))
    assert choices['improved']+choices['worsened']+choices['tied_switches'] == choices['switched']
    # The uncalibrated policy is a pre-specified diagnostic, never a new primary endpoint.
    return dict(observations=kind.size, pairs=int(pairs.sum()), timing=bool(timing),
                practical=bool(usable), preserved=raw_ok, choices=choices, gain=gains,
                mse_gain=clustered(raw_gain), savings=clustered(saved),
                feasible_at_budget=clustered(optimum+saved),
                net={key: loss[:, i].mean() for i, key in enumerate(names)},
                uncalibrated_vs_V=clustered(loss[:, 1]-loss[:, 7]),
                uncalibrated_vs_D=clustered(loss[:, 2]-loss[:, 7]))


def recalc(roots):
    r, t, b = [Path(p)/'results' for p in roots]
    return {'D-routing-05': routing(r), 'D-temporal-05': temporal(t),
            'B-depth-05': {k: depth(b, k) for k in ('base','new')}}


if __name__ == '__main__':
    if len(sys.argv) != 4 or not __debug__:
        raise SystemExit('python3 recheck.py ROUTING TEMPORAL DEPTH')
    print(json.dumps(recalc(sys.argv[1:]), indent=2, allow_nan=False))
