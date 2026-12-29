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


def balanced_rule(a, b, address, truth, confidence, paid, toss):
    """Additional post hoc control. Return address decisions, not correctness labels."""
    n, steps = truth.shape
    out = np.full((n,steps), -1, np.int8)
    buf = np.zeros((n,12), int)
    for t in range(steps):
        ids = np.flatnonzero(paid[:,t])
        past = buf[ids].sum(1)
        choice = np.where(past==0,toss[ids,t],past<0).astype(int)
        out[ids,t] = choice
        tip = np.where(choice==address[ids,t], a[ids,t], b[ids,t])
        credit = np.where(tip==truth[ids,t], 1, -3)
        sign = np.where((choice==0) == (confidence[ids,t] < .75), 1,-1)
        buf[ids,:-1] = buf[ids,1:]
        buf[ids,-1] = credit*sign
    return out


def temporal(root, rule_archive=None):
    rows, extra, cross, later = defaultdict(list), [], [], defaultdict(list)
    nets = ('full','blind','hidden')
    for seed in range(880801, 880814):
        with np.load(root/f'events_{seed}.npz', allow_pickle=False) as z:
            L, truth, A, B, I, C = [z[k] for k in ('L','phase','A','B','I','C')]
            paid, start, onset = z['buy'].astype(bool), z['start'], z['S']
            actions, conf, coin, old = z['action'], z['confidence'], z['coin'], z['cross']
            assert z['switch'].all()
        assert paid.shape == (64, 192) and np.all((onset >= 80) & (onset <= 112))
        assert np.all(paid.reshape(4,16,192).sum(1) == 8)
        assert actions.shape == (2, 2, 8, 64, 192)
        assert ((actions >= 0) == paid).all() and (actions < 2).all() and (actions >= -1).all()
        for tip in (A,B):
            assert not ((tip==L) & (L!=truth)).any()
            for group in (paid,~paid):
                assert np.all(((tip==truth)&group).reshape(2,4,16,192).sum(2)==6)
        for group in (paid,~paid):
            for hit in (False,True):
                for match in (False,True):
                    def total(tip):
                        event = group & ((tip==truth)==hit) & ((tip==L)==match)
                        return event.reshape(2,4,16,192).sum(2)
                    np.testing.assert_array_equal(total(A),total(B))
        dt = np.arange(192)[None,:]-onset[:,None]
        windows = dict(before=(dt >= -48) & (dt < 0), early=(dt >= 0) & (dt < 16),
                       next16=(dt >= 16) & (dt < 32), late=np.arange(192) >= 144)
        np.testing.assert_array_equal(actions[:,0][:,:,dt < 0], actions[:,1][:,:,dt < 0])
        main, aux = {}, {}
        low = paid & (conf < .75)
        high = paid & ~low
        for tag,tip in [('A',A[0]),('B',B[0])]:
            for level,mask in [('low',low),('high',high),('all',paid)]:
                aux[tag+'_'+level] = (tip[mask]==truth[mask]).mean()
            aux[tag+'_disagreement'] = (tip[paid]!=L[paid]).mean()
        aux['low_share'] = low.sum()/paid.sum()
        for j, world in enumerate(('matched','null')):
            for m, mode in enumerate(('stable','change')):
                role = start[:,None] ^ ((dt >= 0) & bool(m))
                codes = actions[j,m]
                assert np.all(codes[6][paid] == role[paid]) and np.all(codes[7][paid] != role[paid])
                use_a = codes == role
                tip = np.where(use_a, A[j], B[j])
                right = accepted(L, truth, tip, conf, paid)
                reward = right.mean((1,2)) - .15*paid.mean()
                if not j:
                    main[mode] = right[0]
                    if m:
                        aux['known_A'] = reward[6]
                        aux['known_B'] = reward[7]
                        for i,name in ((0,'full'),(1,'blind'),(4,'low_rule')):
                            aux[name+'_acc_low'] = right[i][low].mean()
                            if i:
                                aux['vs_'+name+'_low'] = right[0][low].mean()-right[i][low].mean()
                for a, tag in enumerate(nets):
                    r = {k:use_a[a][paid & mask].mean() for k,mask in windows.items()}
                    r.update(reward=reward[a], gain=reward[a]-.5*(reward[6]+reward[7]),
                             rate_A=use_a[a][paid].mean(), paid_final=right[a][paid].mean(),
                             recovery=r['late']-r['early'], vs_rule=reward[a]-reward[3],
                             vs_low=reward[a]-reward[4],vs_blind=reward[a]-reward[1],
                             vs_hidden=reward[a]-reward[2])
                    rows[world+'_'+mode+'_'+tag].append(r)
                rule = balanced_rule(A[j],B[j],role,truth,conf,paid,coin)
                if rule_archive is not None:
                    np.testing.assert_array_equal(rule,rule_archive[str(seed)][j,m])
                pick = rule==role
                won = accepted(L,truth,np.where(pick,A[j],B[j]),conf,paid)
                rew = won.mean()-.15*paid.mean()
                later[world+'_'+mode].append(dict(paid_final=won[paid].mean(),reward=rew,
                    rate_A=pick[paid].mean(),full_minus_rule=reward[0]-rew,
                    **{k:pick[paid & windows[k]].mean() for k in ('before','early','late')}))
        for window in ('early','next16','late'):
            mask = paid & windows[window]
            aux['cost_'+window] = main['stable'][mask].mean()-main['change'][mask].mean()
        extra.append(aux)
        c = {}
        for pair in (I,C):
            assert np.array_equal(pair[0]==truth, pair[1]==truth)
        for code, choice in zip(('00','01','10','11'),old,strict=True):
            i,j = map(int,code)
            selected = choice == (start[:,None] ^ (dt>=0))
            assert np.array_equal(choice>=0,paid)
            won = accepted(L,truth,np.where(selected,I[i],C[j]),conf,paid)
            c['reward_'+code] = won.mean()-.15*paid.mean()
            c['late_'+code] = selected[paid & windows['late']].mean()
        for x,y in [('01','00'),('01','10'),('10','00')]:
            c['diff_'+x+'_'+y] = c['reward_'+x]-c['reward_'+y]
        cross.append(c)
    stats = {tag:estimates(data) for tag,data in rows.items()}
    checks, warnings = {}, {}
    for net in nets:
        key = 'matched_change_'+net
        passing = [880801+i for i,r in enumerate(rows[key]) if
                   min(r['gain'], r['vs_blind']) >= .005 and min(r['before'],r['late']) >= .60
                   and r['recovery'] >= .15]
        bounds = all(stats[key][k]['low'] > v for k,v in
                     dict(gain=0., vs_blind=0., before=.5, late=.5, recovery=0.).items())
        checks[net] = dict(seeds=passing, passing=len(passing), passed=len(passing)>=10 and bounds)
        for mode in ('stable','change'):
            x = stats['null_'+mode+'_'+net]
            warnings[mode+'_'+net] = bool(abs(x['gain']['mean']) > .003 or abs(x['rate_A']['mean']-.5) > .05)
    cs = estimates(cross)
    return dict(observations=13*64*192, paid=13*32*192, checks=checks,
                primary=checks['full']['passed'] and not (warnings['stable_full'] or warnings['change_full']),
                beats_low=bool(stats['matched_change_full']['vs_low']['low']>0),
                warnings=warnings, estimates=stats, paired=estimates(extra), cross=cs,
                replication=bool(min(cs[k]['low'] for k in ('diff_01_00','diff_01_10'))>0),
                posthoc={tag:estimates(data) for tag,data in later.items()})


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
    labels = ('weighted','teacher','direct','rule','force_first','force_second','O','blind',
              'full','flat')
    minimums = dict(vs_teacher=-.002, vs_force_first=.002, vs_force_second=.002,
                    vs_O=.010, vs_blind=.002, vs_random=.005)
    for seed in range(48001, 48014):
        with np.load(root/f'line{seed}.npz', allow_pickle=False) as z:
            p, y = z[panel+'_p'].astype(float), z[panel+'_y']
            actions = z[panel+'_choices'].astype(int)
            proposal = z[panel+'_proposal'].astype(int)
        assert actions.shape == (n, 3, 10) and p.shape == (n, 4)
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
                mac = (4,24,4,0,0,0,0,0,4,4)[i]*(13 + 15*(actions[:, :, i] > 0).mean())
                r['mac_'+key] = mac
                r['reward_'+key] = scores[:, :, i].mean()
                r['charged_'+key] = r['reward_'+key] - .010*mac/288
                if i:
                    r['charged_vs_'+key] = r['charged_weighted']-r['charged_'+key]
        errors = np.take_along_axis(loss[:, None, :], actions, axis=2)
        quota = units[actions]
        extra = np.maximum(0, quota-quota[:, :, 1:2])
        r['weighted_gain'] = r['vs_full']
        r['less_excess'] = extra[:,:,8].mean()-extra[:,:,0].mean()
        r['excess_full'] = extra[:,:,8].mean()
        r['excess_weighted'] = extra[:,:,0].mean()
        r['mse_change'] = (errors[:,:,0]-errors[:,:,8]).mean()
        diff = quota[:,:,0]-quota[:,:,8]
        for tag, group in [('less',diff<0),('equal',diff==0),('more',diff>0)]:
            r[tag+'_fraction'] = group.mean()
            r[tag+'_contribution'] = (group*(scores[:,:,0]-scores[:,:,8])).mean()
        assert abs(sum(r[k+'_contribution'] for k in ('less','equal','more'))-r['weighted_gain']) < 1e-12
        for j, k in enumerate(('low','mid','high')):
            r['weighted_gain_'+k] = (scores[:,j,0]-scores[:,j,8]).mean()
            r['mse_saved_'+k] = (errors[:,j,8]-errors[:,j,0]).mean()
            r['fee_saved_'+k] = prices[j]*(quota[:,j,8]-quota[:,j,0]).mean()
            assert abs(r['weighted_gain_'+k]-r['fee_saved_'+k]-r['mse_saved_'+k]) < 1e-12
            r['O_'+k] = (q[:, j] == 0).mean()
            r['paid_'+k] = q[:, j].mean()
        r['O_rise'] = r['O_high'] - r['O_low']
        r['paid_drop'] = r['paid_low'] - r['paid_high']
        r['mac_ratio'] = r['mac_weighted']/r['mac_teacher']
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
                beats_rule=bool(stats['charged_vs_rule']['low'] > 0), estimates=stats, seeds=[r['seed'] for r in lines if r['passed']])


def depth_all(root):
    panels = {k:depth(root,k) for k in ('held','base','new')}
    h = panels['held']['estimates']
    checks = dict(preserved=panels['held']['primary'], gain=bool(h['weighted_gain']['low'] > 0),
                  less_excess=bool(h['less_excess']['low'] > 0), accuracy_guard=bool(h['mse_change']['high'] < .002),
                  base_guard=bool(panels['base']['estimates']['weighted_gain']['low'] > -.002))
    return dict(panels=panels, checks=checks, primary=all(checks.values()),
                weighting=bool(all(checks.values()) and h['vs_flat']['low']>0))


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
    fields = ('kind','mse','cost','decision','candidate','p','q','d','q0','d0')
    cols = defaultdict(list)
    for seed in (10100001,10200001,10300001):
        for part in ('00','08','16','24','32','40','48'):
            with np.load(root/f'{seed}_{part}.npz', allow_pickle=False) as z:
                for k in fields:
                    cols[k].append(z[k])
    kind, mse, cost, all_actions, alt, p, q, d, q0, d0 = (np.concatenate(cols[k]) for k in fields)
    assert kind.shape == (168, 4, 72)
    pairs = kind == 1
    assert np.all(pairs.sum((1,2)) == 96)
    actions = all_actions[..., 1, :]
    picked = np.take_along_axis(mse, actions, axis=-1)
    raw_ok = [bool(picked[..., 0][kind == k].mean() <= 1.05*mse[..., 0][kind == k].mean())
              for k in range(4)]
    decisions = actions[pairs]
    proposal = alt[..., 1][pairs]
    candidate = decisions[:,4]
    policy, base = decisions[:, 0], decisions[:, 5]
    assert np.all((policy == base) | (policy == candidate))
    assert np.all((candidate == proposal) | (candidate == base))
    switch = policy != base
    pp = np.minimum(1.,2*p)
    for i,(prob,amt) in enumerate(((q,d),(q0,d0),(q,d0),(q0,d))):
        np.testing.assert_array_equal(actions[...,i], np.where(pp*prob*amt>.002,actions[...,5],actions[...,4]))
    e, c = mse[pairs], cost[pairs]
    ix = np.arange(len(base))
    overhead = np.array([15460,15262,15361,15361,15259,14662,15062,0,12288,12288])
    chosen = picked[pairs]
    bill = (np.take_along_axis(c, decisions, axis=1) + overhead)*.003/1e6
    loss = chosen + bill
    raw_gain = chosen[:, 5]-chosen[:, 0]
    tariff_delta = c[ix, candidate] - c[ix, base]
    advantage = e[ix, base]-e[ix, candidate]
    # Only the pairs are in this calculation, so the task type is already fixed.
    strata = zip(ix//96, base, candidate, tariff_delta)
    movable, perm, optimum = matching(strata, switch, advantage)
    rng = np.random.default_rng([10100001, 982])
    draws = rng.integers(56, size=(20000, 3, 56)) + np.arange(3)[None, :, None]*56

    def clustered(x):
        by_life = x.reshape(168, -1).mean(1)
        means = by_life.reshape(3, 56).mean(1)
        low, high = np.percentile(by_life[draws].mean((1, 2)), [2.5, 97.5])
        return dict(mean=by_life.mean(), low=low, high=high,
                    series=means.tolist(), wins=int((means > 0).sum()))

    def wins(x):
        return x['low'] > 0 and x['wins'] >= 2

    names = ('A','B','Q','D','H','V','U','R','J','S')
    gains = {key:clustered(loss[:,i]-loss[:,0]) for i,key in enumerate(names) if i}
    gains['permutation'] = clustered(raw_gain-perm)
    _,perm_all,_ = matching(zip(ix//96,base,proposal,c[ix,proposal]-c[ix,base]),
                            switch,e[ix,base]-e[ix,proposal])
    gains['permutation_all'] = clustered(raw_gain-perm_all)
    veto = policy != candidate
    delta = chosen[:,4]-chosen[:,0]
    saved = bill[:,4]-bill[:,0]
    gains['harm_reduction'] = clustered(np.maximum(0.,delta))
    gains['missed_benefit'] = clustered(np.maximum(0.,-delta))
    gains['fee_saved_vs_H'] = clustered(saved)
    gains['mse_gain_vs_H'] = clustered(delta)
    gains['without_choice_fee'] = clustered(delta+saved+(overhead[0]-overhead[4])*.003/1e6)
    assert abs(gains['H']['mean']-gains['mse_gain_vs_H']['mean']-saved.mean()) < 1e-13
    changeable = int((movable & switch).sum())
    effective = int((movable & switch & (abs(raw_gain) > 1e-10)).sum())
    timing = changeable >= 30 and effective >= 10 and wins(gains['permutation'])
    practical = all(raw_ok) and all(wins(gains[k]) for k in ('U','V','R','J','S'))
    shift = e[ix,proposal]-e[ix,base]
    eligible = base!=proposal
    changed = (abs(shift)>1e-10) & eligible
    harm = (shift>1e-10) & eligible
    scores = {}
    for key,mask,true,est,prior in [('p',eligible,changed,pp,p),('q',changed,harm,q,q0),
                                     ('d',harm,np.clip(shift,0,.1),d,d0)]:
        a,b = (true-est[pairs])**2, (true-prior[pairs])**2
        scores[key] = dict(n=int(mask.sum()), gain=clustered(np.where(mask,b-a,0.)),
                           error=a[mask].mean() if mask.any() else None,
                           baseline_error=b[mask].mean() if mask.any() else None)
    prediction = changed.sum()>=100 and harm.sum()>=50 and all(wins(s['gain']) for s in scores.values())
    improved = int((delta>1e-10).sum())
    worsened = int((delta< -1e-10).sum())
    counts = dict(vetoed=int(veto.sum()), H_switched=int((candidate!=base).sum()), switched=int(switch.sum()),
                  vetoed_effective=improved+worsened, avoided=improved, missed=worsened,
                  unchanged=int(veto.sum())-improved-worsened, movable=changeable, moved_effective=effective)
    assert counts['H_switched']==counts['vetoed']+counts['switched']
    refusal = counts['vetoed']>=30 and improved+worsened>=10 and all(
        wins(gains[k]) for k in ('H','B','harm_reduction'))
    return dict(observations=int(kind.size), pairs=int(pairs.sum()), timing=bool(timing),
                prediction=bool(prediction), refusal=bool(refusal), practical=bool(practical),
                passed=bool(timing and practical and prediction and refusal), scores=scores,
                choices=counts, gain=gains, preserved=raw_ok,
                feasible_at_budget=clustered(optimum+bill[:,5]-bill[:,0]),
                net={key:loss[:, i].mean() for i, key in enumerate(names)})


def recalc(roots):
    r, t, b = [Path(p)/'results' for p in roots]
    return {'D-routing-08': routing(r), 'D-temporal-08': temporal(t),
            'B-depth-08': depth_all(b)}


if __name__ == '__main__':
    if len(sys.argv) != 4 or not __debug__:
        raise SystemExit('python3 recheck.py ROUTING TEMPORAL DEPTH')
    print(json.dumps(recalc(sys.argv[1:]), indent=2, allow_nan=False))
