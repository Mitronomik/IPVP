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


def accepted(L, truth, tip, conf, paid):
    """Fixed threshold, and no free use of an unpurchased reading."""
    return np.where(paid & (conf < .75), tip, L) == truth


def temporal(root):
    rows = defaultdict(list)
    extras = []
    nets = ('frozen','trained','paired')
    names = nets + ('coin','I','C','rule','repair')
    for seed in range(870701, 870714):
        with np.load(root/f'events_{seed}.npz', allow_pickle=False) as z:
            L, truth, I, C = [z[k] for k in ('L', 'phase', 'I', 'C')]
            paid, start, onset = z['buy'].astype(bool), z['start'], z['S']
            actions, conf = z['action'], z['confidence']
            assert z['switch'].all()
        assert paid.shape == (64, 192) and np.all((onset >= 80) & (onset <= 112))
        assert np.all(paid.reshape(4,16,192).sum(1) == 8)
        assert actions.shape == (3, 2, 8, 64, 192)
        assert ((actions >= 0) == paid).all() and (actions < 2).all() and (actions >= -1).all()
        for tip in (I, C):
            assert not ((tip[[0,2]] == L) & (L != truth)).any()
            np.testing.assert_array_equal(tip[0] == truth, tip[1] == truth)
            for mask in (paid, ~paid):
                assert np.all(((tip == truth) & mask).reshape(3,4,16,192).sum(2) == 6)
        dt = np.arange(192)[None, :] - onset[:, None]
        windows = dict(before=(dt >= -48) & (dt < 0), early=(dt >= 0) & (dt < 16),
                       next16=(dt >= 16) & (dt < 32), late=np.arange(192) >= 144)
        np.testing.assert_array_equal(actions[:,0][:,:,dt < 0], actions[:,1][:,:,dt < 0])
        hits, rates = {}, {}
        extra = {}
        for j, world in enumerate(('clean','copy','null')):
            for m, mode in enumerate(('stable','change')):
                role = start[:, None] ^ ((dt >= 0) & bool(m))
                codes = actions[j,m]
                assert np.all(codes[4][paid] == role[paid]) and np.all(codes[5][paid] != role[paid])
                use_i = codes == role
                tip = np.where(use_i, I[j], C[j])
                right = accepted(L, truth, tip, conf, paid)
                reward = right.mean((1,2)) - .15*paid.mean()
                hits[world,mode] = right
                rates[world,mode] = reward
                for a, tag in enumerate(nets):
                    r = {k:use_i[a][paid & mask].mean() for k,mask in windows.items()}
                    r.update(reward=reward[a], gain=reward[a]-.5*(reward[4]+reward[5]),
                             rate_I=use_i[a][paid].mean(), paid_final=right[a][paid].mean(),
                             recovery=r['late']-r['early'], vs_rule=reward[a]-reward[6],
                             vs_repair=reward[a]-reward[7])
                    rows[world+'_'+mode+'_'+tag].append(r)
        for a, tag in enumerate(nets):
            for window in ('early','next16','late'):
                mask = paid & windows[window]
                extra[tag+'_cost_'+window] = (hits['clean','stable'][a][mask].mean() -
                                               hits['clean','change'][a][mask].mean())
        extra['copy_minus_clean_frozen'] = rates['copy','change'][0]-rates['clean','change'][0]
        extra['trained_minus_frozen'] = rates['clean','change'][1]-rates['clean','change'][0]
        extra['trained_minus_paired'] = rates['clean','change'][1]-rates['clean','change'][2]
        extras.append(extra)
    stats = {tag:estimates(data) for tag,data in rows.items()}
    checks, warnings = {}, {}
    for net in nets:
        key = 'clean_change_'+net
        passing = [870701+i for i,r in enumerate(rows[key]) if
                   r['gain'] >= .005 and min(r['before'],r['late']) >= .60 and r['recovery'] >= .15]
        bounds = all(stats[key][k]['low'] > v for k,v in
                     dict(gain=0., before=.5, late=.5, recovery=0.).items())
        checks[net] = dict(seeds=passing, passing=len(passing), passed=len(passing)>=10 and bounds)
        for mode in ('stable','change'):
            x = stats['null_'+mode+'_'+net]
            warnings[mode+'_'+net] = bool(abs(x['gain']['mean']) > .003 or abs(x['rate_I']['mean']-.5) > .05)
    return dict(observations=13*64*192, paid=13*32*192, checks=checks,
                warnings=warnings, estimates=stats, paired=estimates(extras))


def budget_control(u, plan, proposal):
    """Mean for every assignment of the same number of 0, 1 and 2 purchase slots."""
    quota = np.array([0,1,1,2])[plan]
    once = np.take_along_axis(u, proposal[..., None], axis=2)[..., 0]
    means = np.stack([u[..., 0].mean(0), once.mean(0), u[..., 3].mean(0)])
    freq = np.stack([(quota == i).mean(0) for i in range(3)])
    return (freq*means).sum(0).mean()


def depth(root, panel):
    lines, rows = [], []
    n = 4096 if panel == 'held' else 2048
    units = np.array([0, 1, 1, 2])
    prices = np.array([.005, .030, .080])
    labels = ('masked','teacher','direct_masked','rule','force_first','force_second','O','blind',
              'full','direct','old_student','old_direct')
    minimums = dict(vs_teacher=-.002, vs_force_first=.002, vs_force_second=.002,
                    vs_O=.010, vs_blind=.002, vs_random=.005)
    for seed in range(47001, 47014):
        with np.load(root/f'line{seed}.npz', allow_pickle=False) as z:
            p, y = z[panel+'_p'].astype(float), z[panel+'_y']
            actions = z[panel+'_choices'].astype(int)
            proposal = z[panel+'_proposal'].astype(int)
        assert actions.shape == (n, 3, 12) and p.shape == (n, 4)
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
            if i < 4 or i >= 8:
                mac = (4,24,4,0,0,0,0,0,4,4,4,4)[i]*(13 + 15*(actions[:, :, i] > 0).mean())
                r['mac_'+key] = mac
                r['reward_'+key] = scores[:, :, i].mean()
                r['charged_'+key] = r['reward_'+key] - .010*mac/288
                if i:
                    r['charged_vs_'+key] = r['charged_masked']-r['charged_'+key]
        errors = np.take_along_axis(loss[:, None, :], actions, axis=2)
        quota = units[actions]
        extra = np.maximum(0, quota-quota[:, :, 1:2])
        r['mask_gain'] = r['vs_full']
        r['vs_old'] = r['vs_old_student']
        r['less_excess'] = extra[:,:,8].mean()-extra[:,:,0].mean()
        r['excess_full'] = extra[:,:,8].mean()
        r['excess_masked'] = extra[:,:,0].mean()
        r['mse_change'] = (errors[:,:,0]-errors[:,:,8]).mean()
        r['direct_mask_gain'] = (scores[:,:,2]-scores[:,:,9]).mean()
        r['interaction'] = r['mask_gain']-r['direct_mask_gain']
        for j, k in enumerate(('low','mid','high')):
            r['mask_gain_'+k] = (scores[:,j,0]-scores[:,j,8]).mean()
            r['mse_saved_'+k] = (errors[:,j,8]-errors[:,j,0]).mean()
            r['fee_saved_'+k] = prices[j]*(quota[:,j,8]-quota[:,j,0]).mean()
            assert abs(r['mask_gain_'+k]-r['fee_saved_'+k]-r['mse_saved_'+k]) < 1e-12
            r['O_'+k] = (q[:, j] == 0).mean()
            r['paid_'+k] = q[:, j].mean()
        r['O_rise'] = r['O_high'] - r['O_low']
        r['paid_drop'] = r['paid_low'] - r['paid_high']
        r['mac_ratio'] = r['mac_masked']/r['mac_teacher']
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
                distillation=bool(stats['vs_direct_masked']['low'] > 0),
                beats_rule=bool(stats['charged_vs_rule']['low'] > 0), estimates=stats, seeds=[r['seed'] for r in lines if r['passed']])


def depth_all(root):
    panels = {k:depth(root,k) for k in ('held','base','new')}
    h = panels['held']['estimates']
    checks = dict(preserved=panels['held']['primary'], gain=bool(h['mask_gain']['low'] > 0),
                  less_excess=bool(h['less_excess']['low'] > 0), accuracy_guard=bool(h['mse_change']['high'] < .002),
                  base_guard=bool(panels['base']['estimates']['mask_gain']['low'] > -.002))
    return dict(panels=panels, checks=checks, primary=all(checks.values()))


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
    fields = ('kind','mse','cost','decision','candidate','prob','prior','placebo')
    cols = defaultdict(list)
    for seed in (9100001,9200001,9300001):
        for part in ('00','08','16','24','32','40','48'):
            with np.load(root/f'{seed}_{part}.npz', allow_pickle=False) as z:
                for k in fields:
                    cols[k].append(z[k])
    kind, mse, cost, all_actions, alt, prob, freq, placebo = (np.concatenate(cols[k]) for k in fields)
    assert kind.shape == (168, 4, 72)
    pairs = kind == 1
    assert np.all(pairs.sum((1,2)) == 96)
    actions = all_actions[..., 1, :]
    picked = np.take_along_axis(mse, actions, axis=-1)
    raw_ok = [bool(picked[..., 0][kind == k].mean() <= 1.05*mse[..., 0][kind == k].mean())
              for k in range(4)]
    decisions = actions[pairs]
    candidate = alt[..., 1][pairs]
    policy, base = decisions[:, 0], decisions[:, 5]
    assert np.all((policy == base) | (policy == candidate))
    switch = policy != base
    e, c = mse[pairs], cost[pairs]
    ix = np.arange(len(base))
    overhead = np.array([15259, 14959, 14962, 15259, 15062, 14662, 0, 12288, 12288])
    chosen = picked[pairs]
    bill = (np.take_along_axis(c, decisions, axis=1) + overhead)*.003/1e6
    loss = chosen + bill
    raw_gain = chosen[:, 5]-chosen[:, 0]
    tariff_delta = c[ix, candidate] - c[ix, base]
    advantage = e[ix, base]-e[ix, candidate]
    # Only the pairs are in this calculation, so the task type is already fixed.
    strata = zip(ix//96, base, candidate, tariff_delta)
    movable, perm, optimum = matching(strata, switch, advantage)
    rng = np.random.default_rng([9100001, 972])
    draws = rng.integers(56, size=(20000, 3, 56)) + np.arange(3)[None, :, None]*56

    def clustered(x):
        by_life = x.reshape(168, -1).mean(1)
        means = by_life.reshape(3, 56).mean(1)
        low, high = np.percentile(by_life[draws].mean((1, 2)), [2.5, 97.5])
        return dict(mean=by_life.mean(), low=low, high=high,
                    series=means.tolist(), wins=int((means > 0).sum()))

    def wins(x):
        return x['low'] > 0 and x['wins'] >= 2

    names = ('H','N','F','P','U','V','R','J','S')
    gains = {key: clustered(loss[:, i]-loss[:, 0]) for i, key in enumerate(names) if i}
    gains['permutation'] = clustered(raw_gain-perm)
    changeable = int((movable & switch).sum())
    effective = int((movable & switch & (abs(raw_gain) > 1e-10)).sum())
    timing = changeable >= 30 and effective >= 10 and wins(gains['permutation'])
    contribution = all(wins(gains[k]) for k in names[1:4])
    practical = all(raw_ok) and all(wins(gains[k]) for k in names[4:])
    change = np.abs(e[:,[0,0,1]]-e[:,[1,2,2]]) > 1e-10
    scores = {name:(p[pairs]-change)**2 for name,p in zip(('H','F','P'),(prob,freq,placebo))}
    delta_brier = {name:clustered(scores[name]-scores['H']) for name in ('F','P')}
    changed = int(change.any(1).sum())
    discrimination = changed >= 100 and all(wins(d) for d in delta_brier.values())
    diff_n = chosen[:, 1]-chosen[:, 0]
    cost_n = bill[:, 1]-bill[:, 0]
    different = decisions[:,1] != decisions[:,0]
    vs_n = dict(disagree=int(different.sum()), improved=int((diff_n>1e-10).sum()),
                worsened=int((diff_n < -1e-10).sum()),
                ties=int((different & (abs(diff_n)<=1e-10)).sum()),
                mse_gain=clustered(diff_n), fee_saved=clustered(cost_n))
    assert abs(gains['N']['mean']-vs_n['mse_gain']['mean']-vs_n['fee_saved']['mean']) < 1e-12
    saved = bill[:, 5]-bill[:, 0]
    choices = dict(switched=int(switch.sum()), movable=changeable, moved_effective=effective,
                   improved=int((raw_gain > 1e-10).sum()), worsened=int((raw_gain < -1e-10).sum()),
                   tied_switches=int((switch & (abs(raw_gain) <= 1e-10)).sum()))
    assert choices['improved']+choices['worsened']+choices['tied_switches'] == choices['switched']
    assert np.all((optimum-raw_gain).reshape(168,96).mean(1) >= -1e-12)
    return dict(observations=kind.size, pairs=int(pairs.sum()), timing=bool(timing),
                discrimination=bool(discrimination), contribution=bool(contribution), practical=bool(practical),
                passed=bool(timing and practical and discrimination and contribution),
                changed_windows=changed, brier={k:x.mean() for k,x in scores.items()},
                delta_brier=delta_brier, vs_N=vs_n,
                preserved=raw_ok, choices=choices, gain=gains,
                mse_gain=clustered(raw_gain), savings=clustered(saved),
                feasible_at_budget=clustered(optimum+saved),
                net={key:loss[:, i].mean() for i, key in enumerate(names)})


def recalc(roots):
    r, t, b = [Path(p)/'results' for p in roots]
    return {'D-routing-07': routing(r), 'D-temporal-07': temporal(t),
            'B-depth-07': depth_all(b)}


if __name__ == '__main__':
    if len(sys.argv) != 4 or not __debug__:
        raise SystemExit('python3 recheck.py ROUTING TEMPORAL DEPTH')
    print(json.dumps(recalc(sys.argv[1:]), indent=2, allow_nan=False))
