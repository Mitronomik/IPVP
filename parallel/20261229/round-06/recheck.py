"""Independent scoring of experimental records. No neural or training code required."""
from pathlib import Path
from collections import defaultdict
import json
import sys
import numpy as np


def t13(values):
    z = np.asarray(values, float)
    assert z.shape == (13,) and np.all(np.isfinite(z))
    m, d = z.mean(), 2.178813*z.std(ddof=1)/np.sqrt(13)
    return dict(mean=m, low=m-d, high=m+d)


def estimates(rows):
    assert len(rows) == 13 and all(r.keys() == rows[0].keys() for r in rows)
    return {k: t13([r[k] for r in rows]) for k in rows[0]}


def address_scores(L, truth, I, C, paid, role, code):
    """Hold the paid address path fixed while varying use of the readings."""
    assert np.array_equal(code >= 0, paid) and (code < 4).all()
    is_i = (code % 2 == role)
    advice = np.where(is_i, I, C)
    adopted = code >= 2
    cost = .15*paid.mean()
    right = (L == truth)
    final = np.where(adopted, advice, L) == truth
    automatic = np.where(paid, advice, L) == truth
    protect = paid & right & (advice != L)
    correct = paid & ~right & (advice == truth)
    assert np.any(protect) and np.any(correct)
    return dict(net=final.mean()-cost, auto=automatic.mean()-cost,
                paid_advice=automatic[paid].mean(), paid_final=final[paid].mean(),
                protect_n=int(protect.sum()), correct_n=int(correct.sum()),
                reject_right=(~adopted)[protect].mean(), reject_tip=(~adopted)[correct].mean(),
                paid_damage=(~final)[paid & right].mean(), paid_repair=final[paid & ~right].mean(),
                accuracy=final.mean()), is_i


def temporal(root):
    lines, rows = [], []
    limits = dict(before=.60, late=.60, recovery=.15, refusal_gap=.25,
                  vs_coin=.005, vs_auto=.015)
    for seed in range(860601, 860614):
        with np.load(root/f'events_{seed}.npz', allow_pickle=False) as z:
            L, truth, I, C = [z[k] for k in ('L', 'phase', 'I', 'C')]
            paid, start, onset = z['buy'].astype(bool), z['start'], z['S']
            actions, conf = z['action'], z['confidence']
        assert paid.shape == (64, 192) and np.all((onset >= 80) & (onset <= 112))
        assert np.all(paid.reshape(4,16,192).sum(1) == 8)
        for mask in (paid, ~paid):
            for tip in (I, C):
                assert np.all(((tip == truth) & mask).reshape(4,16,192).sum(1) == 6)
        dt = np.arange(192)[None, :] - onset[:, None]
        before = (dt >= -48) & (dt < 0)
        early = (dt >= 0) & (dt < 16)
        late = np.broadcast_to(np.arange(192) >= 144, paid.shape)
        np.testing.assert_array_equal(actions[0][:, dt < 0], actions[1][:, dt < 0])
        r = dict(always_L=(L == truth).mean(), raw_I=(I == truth)[paid].mean(),
                 raw_C=(C == truth)[paid].mean())
        for j, prefix in enumerate(('stable_', '')):
            role = start[:, None] ^ ((dt >= 0) & bool(j))
            scored = {}
            for name, a in zip(('net','coin','empty','I','C','rule'), actions[j], strict=True):
                arm, independent = address_scores(L, truth, I, C, paid, role, a)
                if name == 'net':
                    for key in ('protect_n','correct_n','accuracy','paid_final','paid_advice',
                                'paid_repair','paid_damage','reject_right','reject_tip'):
                        r[prefix+key] = arm[key]
                    for label, mask in [('before',before),('early',early),('late',late)]:
                        r[prefix+label] = independent[mask & paid].mean()
                    tip = np.where(independent, I, C)
                    threshold = np.where(paid & (conf < .75), tip, L)
                    r[prefix+'vs_threshold'] = arm['net'] - ((threshold == truth).mean()-.15*paid.mean())
                scored[name] = arm
            chosen, coin = scored['net'], scored['coin']
            r[prefix+'net'] = chosen['net']
            r[prefix+'auto'] = chosen['auto']
            r[prefix+'coin'] = coin['net']
            r[prefix+'auto_coin'] = coin['auto']
            for name in ('coin','empty','I','C','rule'):
                r[prefix+'vs_'+name] = chosen['net']-scored[name]['net']
            r[prefix+'vs_auto'] = chosen['net'] - chosen['auto']
            gap_auto = chosen['auto'] - coin['auto']
            r[prefix+'auto_selection'] = gap_auto
            r[prefix+'interaction'] = r[prefix+'vs_coin']-gap_auto
            r[prefix+'recovery'] = r[prefix+'late']-r[prefix+'early']
            r[prefix+'refusal_gap'] = chosen['reject_right']-chosen['reject_tip']
        passed = (min(r['protect_n'],r['correct_n']) >= 100 and
                  all(r[k] >= v for k,v in limits.items()))
        rows.append(r)
        lines.append(dict(seed=seed, passed=bool(passed), **r))
    stats = estimates(rows)
    passing = sum(r['passed'] for r in lines)
    ok = passing >= 10 and all(stats[k]['low'] > (.5 if k in ('before','late') else 0)
                               for k in limits)
    return dict(cases_per_world=13*64*192, paid_per_world=13*32*192,
                passing=passing, primary=bool(ok), estimates=stats, lines=lines)


def budget_control(u, plan, proposal):
    """Mean for every assignment of the same number of 0, 1 and 2 purchase slots."""
    quota = np.array([0,1,1,2])[plan]
    once = np.take_along_axis(u, proposal[..., None], axis=2)[..., 0]
    means = np.stack([u[..., 0].mean(0), once.mean(0), u[..., 3].mean(0)])
    freq = np.stack([(quota == i).mean(0) for i in range(3)])
    return (freq*means).sum(0).mean()


def depth(root, panel):
    lines, rows = [], []
    n = 4096 if panel == 'base' else 2048
    units = np.array([0, 1, 1, 2])
    prices = np.array([.005, .030, .080])
    labels = ('student','teacher','direct','rule','force_first','force_second','O','blind')
    minimums = dict(vs_teacher=-.002, vs_force_first=.002, vs_force_second=.002,
                    vs_O=.010, vs_blind=.002, vs_random=.005)
    for seed in range(46001, 46014):
        with np.load(root/f'line{seed}.npz', allow_pickle=False) as z:
            p, y = z[panel+'_p'].astype(float), z[panel+'_y']
            actions = z[panel+'_choices'].astype(int)
            proposal = z[panel+'_proposal'].astype(int)
        assert actions.shape == (n, 3, 8) and p.shape == (n, 4)
        assert np.all((0 <= actions) & (actions <= 3))
        net = actions[:, :, 0]
        q = units[net]
        assert np.all(net == np.where(q == 0, 0, actions[:, :, 4]))
        assert np.all(actions[:, :, 5] == 3*(q > 0))
        assert np.all(actions[:, :, 7] == net[:, 1:2])
        loss = (p-y[:, None])**2
        u = .24 - loss[:, None, :] - prices[None, :, None]*units[None, None, :]
        scores = np.take_along_axis(u, actions, axis=2)
        value = scores[:, :, 0]
        r = dict(mean_paid=q.mean(), agreement=(net == actions[:, :, 1]).mean(),
                 vs_random=value.mean()-budget_control(u, net, proposal))
        for i, key in enumerate(labels):
            delta = value - scores[:, :, i]
            if i:
                r['vs_'+key] = delta[:, [0, 2]].mean() if key == 'blind' else delta.mean()
            if i < 4:
                mac = (4,24,4,0)[i]*(13 + 15*(actions[:, :, i] > 0).mean())
                r['mac_'+key] = mac
                r['reward_'+key] = scores[:, :, i].mean()
                r['charged_'+key] = r['reward_'+key] - .010*mac/288
                if i:
                    r['charged_vs_'+key] = r['charged_student']-r['charged_'+key]
        for j, k in enumerate(('low','mid','high')):
            r['O_'+k] = (q[:, j] == 0).mean()
            r['paid_'+k] = q[:, j].mean()
        r['O_rise'] = r['O_high'] - r['O_low']
        r['paid_drop'] = r['paid_low'] - r['paid_high']
        r['mac_ratio'] = r['mac_student']/r['mac_teacher']
        counts = np.bincount(net.ravel(), minlength=4)
        passed = (min(counts) >= 200 and r['O_rise'] >= .10 and r['paid_drop'] >= .25 and
                  r['mac_ratio'] <= .25 and r['charged_vs_teacher'] > 0 and
                  all(r[k] >= v for k, v in minimums.items()))
        rows.append(r)
        lines.append(dict(seed=seed, passed=bool(passed), counts=counts.tolist(), **r))
    stats = estimates(rows)
    passing = sum(r['passed'] for r in lines)
    bounds = {k: 0. for k in minimums}
    bounds.update(vs_teacher=-.002, charged_vs_teacher=0.)
    primary = passing >= 10 and all(stats[k]['low'] > v for k, v in bounds.items())
    return dict(observations=13*n, priced_cases=13*n*3, passing=passing, primary=bool(primary),
                distillation=bool(stats['vs_direct']['low'] > 0),
                beats_rule=bool(stats['charged_vs_rule']['low'] > 0), estimates=stats, lines=lines)


def matching(strata, switch, delta):
    """Within each stratum, redistribute only switch flags, preserving their count."""
    cells = defaultdict(list)
    for i, key in enumerate(strata):
        cells[tuple(key)].append(i)
    movable = np.zeros(len(switch), bool)
    perm = np.empty(len(switch))
    optimum = np.empty(len(switch))
    for cell in cells.values():
        n = len(cell)
        m = int(switch[cell].sum())
        movable[cell] = (0 < m < n)
        perm[cell] = delta[cell].mean() * (m/n)
        optimum[cell] = np.sort(delta[cell])[::-1][:m].sum()/n
    return movable, perm, optimum


def routing(root):
    fields = ('kind', 'mse', 'cost', 'decision', 'candidate')
    cols = defaultdict(list)
    for seed in (8100001,8200001,8300001):
        for part in ('00','14','28','42'):
            with np.load(root/f'{seed}_{part}.npz', allow_pickle=False) as z:
                for k in fields:
                    cols[k].append(z[k])
    kind, mse, cost, all_actions, alt = (np.concatenate(cols[k]) for k in fields)
    assert kind.shape == (168, 4, 72)
    pairs = kind == 1
    assert np.all(pairs.sum((1,2)) == 96)
    actions = all_actions[..., 1, :]
    picked = np.take_along_axis(mse, actions, axis=-1)
    raw_ok = [bool(picked[..., 0][kind == k].mean() <= 1.05*mse[..., 0][kind == k].mean())
              for k in range(4)]
    decisions = actions[pairs]
    candidate = alt[..., 1][pairs]
    policy, base = decisions[:, 0], decisions[:, 2]
    assert np.all((policy == base) | (policy == candidate))
    switch = policy != base
    e, c = mse[pairs], cost[pairs]
    ix = np.arange(len(base))
    overhead = np.array([15062, 15062, 14662, 14860, 0, 12288, 12288])
    chosen = picked[pairs]
    bill = (np.take_along_axis(c, decisions, axis=1) + overhead)*.003/1e6
    loss = chosen + bill
    raw_gain = chosen[:, 2]-chosen[:, 0]
    tariff_delta = c[ix, candidate] - c[ix, base]
    advantage = e[ix, base]-e[ix, candidate]
    # Only the pairs are in this calculation, so the task type is already fixed.
    strata = zip(ix//96, base, candidate, tariff_delta)
    movable, perm, optimum = matching(strata, switch, advantage)
    rng = np.random.default_rng([8100001, 961])
    draws = rng.integers(56, size=(20000, 3, 56)) + np.arange(3)[None, :, None]*56

    def clustered(x):
        by_life = x.reshape(168, 96).mean(1)
        means = by_life.reshape(3, 56).mean(1)
        low, high = np.percentile(by_life[draws].mean((1, 2)), [2.5, 97.5])
        return dict(mean=by_life.mean(), low=low, high=high,
                    series=means.tolist(), wins=int((means > 0).sum()))

    def wins(x):
        return x['low'] > 0 and x['wins'] >= 2

    names = ('U','C','V','D','R','J','S')
    gains = {key: clustered(loss[:, i]-loss[:, 0]) for i, key in enumerate(names) if i}
    gains['permutation'] = clustered(raw_gain-perm)
    changeable = int((movable & switch).sum())
    effective = int((movable & switch & (abs(raw_gain) > 1e-10)).sum())
    timing = changeable >= 30 and effective >= 10 and wins(gains['permutation'])
    transfer = all(wins(gains[k]) for k in names[1:4])
    practical = transfer and all(raw_ok) and all(wins(gains[k]) for k in names[4:])
    saved = bill[:, 2]-bill[:, 0]
    choices = dict(switched=int(switch.sum()), movable=changeable, moved_effective=effective,
                   improved=int((raw_gain > 1e-10).sum()), worsened=int((raw_gain < -1e-10).sum()),
                   tied_switches=int((switch & (abs(raw_gain) <= 1e-10)).sum()))
    assert choices['improved']+choices['worsened']+choices['tied_switches'] == choices['switched']
    assert np.all((optimum-raw_gain).reshape(168,96).mean(1) >= -1e-12)
    return dict(observations=kind.size, pairs=int(pairs.sum()), timing=bool(timing),
                transfer=bool(transfer), practical=bool(practical), passed=bool(timing and practical),
                preserved=raw_ok, choices=choices, gain=gains,
                mse_gain=clustered(raw_gain), savings=clustered(saved),
                feasible_at_budget=clustered(optimum+saved),
                net={key:loss[:, i].mean() for i, key in enumerate(names)})


def recalc(roots):
    r, t, b = [Path(p)/'results' for p in roots]
    return {'D-routing-06': routing(r), 'D-temporal-06': temporal(t),
            'B-depth-06': {k:depth(b, k) for k in ('base','new')}}


if __name__ == '__main__':
    if len(sys.argv) != 4 or not __debug__:
        raise SystemExit('python3 recheck.py ROUTING TEMPORAL DEPTH')
    print(json.dumps(recalc(sys.argv[1:]), indent=2, allow_nan=False))
