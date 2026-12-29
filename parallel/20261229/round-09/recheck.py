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
    """Prespecified balanced control. Return address decisions, not correctness labels."""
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


def temporal(root):
    worlds = ['strong','weak','null']
    modes = ['stable','single','triple']
    rows = defaultdict(list)
    required = dict(gain=.005, vs_blind=.005, before=.60, late=.60, recovery=.15)
    bounds = dict(gain=0, vs_blind=0, before=.5, late=.5, recovery=0)
    for seed in range(890901, 890914):
        with np.load(root/f'events_{seed}.npz', allow_pickle=False) as z:
            L, truth, A, B = [z[k] for k in ('L','phase','A','B')]
            paid, start, onset = z['buy'].astype(bool), z['start'], z['S']
            actions, conf, coin = z['action'], z['confidence'], z['coin']
            changes, mix = z['times'], z['strong_mask']
        assert np.all(changes[:,1] == onset) and (np.diff(changes,axis=1)>=28).all()
        assert np.all((changes>=[44,80,140]) & (changes<=[52,112,148]))
        assert paid.shape == (64, 192) and np.all((onset >= 80) & (onset <= 112))
        assert np.all(paid.reshape(4,16,192).sum(1) == 8)
        assert actions.shape == (3, 3, 6, 64, 192)
        assert ((actions >= 0) == paid).all() and (actions < 2).all() and (actions >= -1).all()
        for tip in (A,B):
            assert (tip[1]==np.where(mix,tip[0],tip[2])).all()
            assert not ((tip==L) & (L!=truth)).any()
            for group in (paid,~paid):
                assert np.all(((tip==truth)&group).reshape(3,4,16,192).sum(2)==6)
        for group in (paid,~paid):
            for hit in (False,True):
                for match in (False,True):
                    def total(tip):
                        event = group & ((tip==truth)==hit) & ((tip==L)==match)
                        return event.reshape(3,4,16,192).sum(2)
                    np.testing.assert_array_equal(total(A),total(B))
        for m, mode in enumerate(modes):
            times = changes[:, [[],[1],[0,1,2]][m]]
            role = np.broadcast_to(start[:,None], paid.shape).copy()
            windows = {}
            after = np.zeros_like(paid)
            for i, t in enumerate(times.T, 1):
                dt = np.arange(192)-t[:,None]
                role ^= (dt >= 0)
                after |= (dt>=0)&(dt<16)
                suffix = '2' if m == 1 else str(i)
                windows['early'+suffix] = (dt>=0)&(dt<12)
                windows['late'+suffix] = (dt>=16)&(dt<28)
                if m == 1:
                    windows.update(before=(dt>=-48)&(dt<0),early=after,
                                   late=np.arange(192)>=144)
            assert after.sum()==16*len(times)*times.shape[1]
            if m:
                same = np.arange(192)<times[:,:1]
                np.testing.assert_array_equal(actions[:,0][:,:,same],actions[:,m][:,:,same])
            for w, world in enumerate(worlds):
                action = actions[w,m]
                rule = balanced_rule(A[w],B[w],role,truth,conf,paid,coin)
                np.testing.assert_array_equal(action[2],rule)
                for k, expected in enumerate((coin,role,1-role),3):
                    np.testing.assert_array_equal(action[k][paid],expected[paid])
                pick = action == role
                hits = accepted(L, truth, np.where(pick,A[w],B[w]), conf, paid).astype(float)
                reward = hits.mean(axis=(1,2)) - .15*paid.mean()
                exact = reward[4:].mean()
                r = dict(rate_A=pick[0,paid].mean(), gain=reward[0]-exact,
                         expected_coin=exact, reward=reward[0], accuracy=hits[0].mean(),
                         paid_final=hits[0,paid].mean())
                for k, tag in enumerate(('blind','balanced','coin','A','B'),1):
                    r['vs_'+tag] = reward[0]-reward[k]
                for name, mask in windows.items():
                    r[name] = pick[0,mask&paid].mean()
                    if name.startswith('late'):
                        r['recovery'+name[4:]] = r[name]-r['early'+name[4:]]
                diff = hits[0]-hits[2]
                for tag, mask in [('initial',after), ('rest',~after)]:
                    if mask.any():
                        r[tag+'_difference'] = diff[mask].mean()
                    r[tag+'_contribution'] = (mask*diff).mean()
                assert abs(r['initial_contribution']+r['rest_contribution']-r['vs_balanced'])<1e-12
                rows[world,mode].append(r)
    cells, change = {}, {}
    for w in worlds:
        cells[w] = {}
        for m in modes:
            group = rows[w,m]
            stats = estimates(group)
            item = dict(estimates=stats)
            if m == 'single':
                n = sum(all(r[k]>=v for k,v in required.items()) for r in group)
                ok = all(stats[k]['low']>v for k,v in bounds.items())
                item.update(passing=n, lower_bounds=bool(ok), passed=bool(ok and n>=10))
            if m == 'triple':
                shifts = [bool(stats['late'+j]['low']>.50 and stats['recovery'+j]['low']>0)
                          for j in ('1','2','3')]
                item.update(shifts=shifts, passed=bool(all(shifts) and stats['gain']['low']>0
                                                       and stats['vs_blind']['low']>0))
            if w == 'null':
                item['warning'] = bool(abs(stats['gain']['mean'])>.003 or abs(stats['rate_A']['mean']-.5)>.05)
            cells[w][m] = item
        change[w] = t13([a['vs_balanced']-b['vs_balanced']
                         for a,b in zip(rows[w,'stable'], rows[w,'triple'])])
    clean = not any(cells['null'][m]['warning'] for m in modes)
    comparison = {}
    for w in worlds[:2]:
        comparison[w] = {}
        for m in modes:
            interval = cells[w][m]['estimates']['vs_balanced']
            comparison[w][m] = ('blocked' if not clean else 'full' if interval['low']>0 else
                                'balanced' if interval['high']<0 else 'uncertain')
    return dict(cells=cells, null_ok=clean, primary=clean and cells['weak']['single']['passed'],
                replication=clean and cells['strong']['single']['passed'],
                adaptation={w:clean and cells[w]['triple']['passed'] for w in worlds[:2]},
                comparison=comparison, uniform=all(v=='full' for c in comparison.values() for v in c.values()),
                stable_minus_triple=change, declines={w:bool(clean and change[w]['low']>0) for w in worlds[:2]})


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
    labels = ('split','teacher','direct','rule','force_first','force_second','O','blind',
              'joint','flat','weighted','full','force_C','force_I','joint_pay','joint_offer')
    minimums = dict(vs_teacher=-.002, vs_force_first=.002, vs_force_second=.002,
                    vs_O=.010, vs_blind=.002, vs_random=.005)
    for seed in range(49001, 49014):
        with np.load(root/f'line{seed}.npz', allow_pickle=False) as z:
            p, y = z[panel+'_p'].astype(float), z[panel+'_y']
            actions = z[panel+'_choices'].astype(int)
            proposal = z[panel+'_proposal'].astype(int)
            other = z[panel+'_joint_proposal'].astype(int)
            pair = z[panel+'_both_forced'].astype(int)
        assert np.isin([proposal,other],[1,2]).all()
        assert np.isin(pair[:,:,0],[1,3]).all() and np.isin(pair[:,:,1],[2,3]).all()
        assert actions.shape == (n, 3, 16) and p.shape == (n, 4)
        assert np.all((0 <= actions) & (actions <= 3))
        net = actions[:, :, 0]
        q = units[net]
        assert np.all(net == np.where(q == 0, 0, actions[:, :, 4]))
        assert np.all(actions[:, :, 5] == 3*(q > 0))
        assert np.all(actions[:, :, 7] == net[:, 1:2])
        first = np.where(proposal==1,pair[:,:,0],pair[:,:,1])
        alt = np.where(other==1,pair[:,:,0],pair[:,:,1])
        joint = actions[:,:,8] > 0
        assert np.array_equal(actions[:,:,4],first)
        assert np.array_equal(actions[:,:,8],joint*alt)
        assert np.array_equal(actions[:,:,12:14],pair*(q>0)[:,:,None])
        assert np.array_equal(actions[:,:,14],joint*first)
        assert np.array_equal(actions[:,:,15],(q>0)*alt)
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
            if i < 4 or 8 <= i <= 11:
                mac = (4,24,4,0,0,0,0,0,4,4,4,4)[i]*(13 + 15*(actions[:, :, i] > 0).mean())
                r['mac_'+key] = mac
                r['reward_'+key] = scores[:, :, i].mean()
                r['charged_'+key] = r['reward_'+key] - .010*mac/288
                if i:
                    r['charged_vs_'+key] = r['charged_split']-r['charged_'+key]
        errors = np.take_along_axis(loss[:, None, :], actions, axis=2)
        quota = units[actions]
        extra = np.maximum(0, quota-quota[:, :, 1:2])
        r.update(split_gain=r['vs_joint'], less_excess=(extra[:,:,8]-extra[:,:,0]).mean(),
                 mse_change=(errors[:,:,0]-errors[:,:,8]).mean(),
                 charge_gain=r['charged_vs_joint'])
        mandatory = np.take_along_axis(u,pair,axis=2)
        for i,k in enumerate(('C','I')):
            r['paid_'+k] = int(((q>0)&(proposal==i+1)).sum())
            r['mandatory_vs_'+k] = (scores[:,:,4]-mandatory[:,:,i]).mean()
        pay, resource = contributions(value,scores[:,:,8],scores[:,:,14],scores[:,:,15])
        assert np.allclose(pay+resource,value-scores[:,:,8],rtol=0,atol=1e-14)
        r['pay'] = pay.mean()
        r['resource'] = resource.mean()
        for j,k in enumerate(('low','mid','high')):
            r['pay_'+k] = pay[:,j].mean()
            r['resource_'+k] = resource[:,j].mean()
            r['split_gain_'+k] = (value[:,j]-scores[:,j,8]).mean()
            r['less_excess_'+k] = (extra[:,j,8]-extra[:,j,0]).mean()
            r['mse_saved_'+k] = (errors[:,j,8]-errors[:,j,0]).mean()
            r['fee_saved_'+k] = prices[j]*(quota[:,j,8]-quota[:,j,0]).mean()
            assert abs(r['split_gain_'+k]-r['fee_saved_'+k]-r['mse_saved_'+k])<1e-12
            r['O_'+k] = (q[:, j] == 0).mean()
            r['paid_'+k] = q[:, j].mean()
        r['O_rise'] = r['O_high'] - r['O_low']
        r['paid_drop'] = r['paid_low'] - r['paid_high']
        r['mac_ratio'] = r['mac_split']/r['mac_teacher']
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
    both = sum(bool(r['passed'] and min(r['paid_C'],r['paid_I'])>=200) for r in lines)
    return dict(observations=13*n, priced_cases=13*n*3, passing=passing, preserved=bool(primary),
                both=both, estimates=stats, seeds=[r['seed'] for r in lines if r['passed']])


def contributions(split, joint, joint_pay, joint_offer):
    """Average each marginal contrast across both replacement orders."""
    return ((split-joint_pay+joint_offer-joint)/2, (split-joint_offer+joint_pay-joint)/2)


def depth_all(root):
    panels = {k:depth(root,k) for k in ('held','base','new')}
    h = panels['held']['estimates']
    checks = dict(preserved=panels['held']['preserved'], paid_both=panels['held']['both']>=10,
                  useful_C=bool(h['vs_force_I']['low']>0), useful_I=bool(h['vs_force_C']['low']>0))
    primary = all(checks.values())
    checks.update(gain=bool(h['split_gain']['low']>0), less_excess=bool(h['less_excess']['low']>0),
                  accuracy_guard=bool(h['mse_change']['high']<.002),
                  base_guard=bool(panels['base']['estimates']['split_gain']['low']>-.002))
    extra = {k:bool(h[k]['low']>0) for k in ('vs_flat','vs_weighted','vs_direct','charged_vs_rule')}
    return dict(panels=panels, checks=checks, primary=primary, separation=all(checks.values()),
                additional=extra)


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
    fields = ('kind','mse','cost','decision','candidate','p','q','d0','q0','b0')
    cols = defaultdict(list)
    for seed in (20100001,21100001,22100001):
        for part in (f'{j:02d}' for j in range(0,168,8)):
            with np.load(root/f'{seed}_{part}.npz', allow_pickle=False) as z:
                for k in fields:
                    cols[k].append(z[k])
    kind, mse, cost, all_actions, alt, p, q, d0, q0, b0 = (np.concatenate(cols[k]) for k in fields)
    assert kind.shape == (504, 4, 72)
    for k,n in enumerate([24,24,12,12]):
        assert ((kind == k).sum(2) == n).all()
    assert ((all_actions>=0)&(all_actions<=2)).all()
    assert np.isfinite(mse).all() and (mse>=0).all()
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
    for a in (p,q,q0,b0,d0):
        assert np.isfinite(a).all() and (a>=0).all() and (a<=1.).all()
    assert max(b0.max(),d0.max())<=.1+1e-14
    loss_x, loss_b = p*q*d0, p*q0*d0
    gain_x, gain_b = p*(1-q)*b0, p*(1-q0)*b0
    cost_d = (np.take_along_axis(cost,alt[...,1:2],axis=3)[...,0]
              -np.take_along_axis(cost,actions[...,5:6],axis=3)[...,0])*.003/1e6
    vetoes = {0:loss_x+cost_d>gain_x, 1:loss_x+cost_d>gain_b, 2:loss_b+cost_d>gain_b,
              3:np.minimum(1,2*p)*q*d0>.002, 10:loss_x>.002}
    for i, refuse in vetoes.items():
        np.testing.assert_array_equal(actions[...,i], np.where(refuse,actions[...,5],actions[...,4]))
    e, c = mse[pairs], cost[pairs]
    ix = np.arange(len(base))
    overhead = np.array([15364,15364,15265,15361,15259,14662,15062,0,12288,12288,15360])
    chosen = picked[pairs]
    bill = (np.take_along_axis(c, decisions, axis=1) + overhead)*.003/1e6
    loss = chosen + bill
    raw_gain = chosen[:, 5]-chosen[:, 0]
    tariff_delta = c[ix, candidate] - c[ix, base]
    advantage = e[ix, base]-e[ix, candidate]
    # Only the pairs are in this calculation, so the task type is already fixed.
    strata = zip(ix//96, base, candidate, tariff_delta)
    movable, perm, optimum = matching(strata, switch, advantage)
    rng = np.random.default_rng([20100001, 992])
    draws = rng.integers(168, size=(20000, 3, 168)) + np.arange(3)[None, :, None]*168

    def clustered(x):
        by_life = x.reshape(504, -1).mean(1)
        means = by_life.reshape(3, 168).mean(1)
        low, high = np.percentile(by_life[draws].mean((1, 2)), [2.5, 97.5])
        return dict(mean=by_life.mean(), low=low, high=high,
                    series=means.tolist(), wins=int((means > 0).sum()))

    def wins(x):
        return x['low'] > 0 and x['wins'] >= 2

    names = ('X','F','B','Q','H','V','U','R','J','S','K')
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
    decomposition = {}
    for i, k in [(3,'Q'),(4,'H')]:
        diff = chosen[:,i]-chosen[:,0]
        fees = bill[:,i]-bill[:,0]
        parts = dict(improvement=clustered(diff.clip(min=0)), worsening=clustered((-diff).clip(min=0)),
                     fee_savings=clustered(fees), changed=int((decisions[:,i]!=policy).sum()))
        assert abs(parts['improvement']['mean']-parts['worsening']['mean']
                   +parts['fee_savings']['mean']-gains[k]['mean']) < 1e-14
        decomposition[k] = parts
    scores = {}
    eligible = base != candidate
    for key, target, forecast, reference in [
            ('benefit',advantage.clip(0,.1),gain_x,gain_b),
            ('net',advantage.clip(-.1,.1),gain_x-loss_x,gain_b-loss_b)]:
        a = (target-forecast[pairs])**2
        b = (target-reference[pairs])**2
        scores[key] = dict(n=int(eligible.sum()), gain=clustered((b-a)*eligible),
                           error=a[eligible].mean(), baseline_error=b[eligible].mean())
    better = int((advantage>1e-10).sum())
    worse = int((advantage< -1e-10).sum())
    prediction = min(better,worse)>=50 and all(wins(s['gain']) for s in scores.values())
    scores['outcomes'] = dict(better=better, worse=worse, tied=int(eligible.sum())-better-worse)
    improved = int((delta>1e-10).sum())
    worsened = int((delta< -1e-10).sum())
    counts = dict(vetoed=int(veto.sum()), H_switched=int((candidate!=base).sum()), switched=int(switch.sum()),
                  vetoed_effective=improved+worsened, avoided=improved, missed=worsened,
                  unchanged=int(veto.sum())-improved-worsened, movable=changeable, moved_effective=effective)
    assert counts['H_switched']==counts['vetoed']+counts['switched']
    decision = counts['vetoed']>=30 and improved+worsened>=10 and all(
        wins(gains[k]) for k in ('H','Q','F'))
    return dict(observations=int(kind.size), pairs=int(pairs.sum()), timing=bool(timing),
                prediction=bool(prediction), decision=bool(decision), practical=bool(practical),
                passed=bool(timing and practical and prediction and decision), scores=scores,
                choices=counts, gain=gains, decomposition=decomposition, preserved=raw_ok,
                feasible_at_budget=clustered(optimum+bill[:,5]-bill[:,0]),
                net={key:loss[:, i].mean() for i, key in enumerate(names)})


def recalc(roots):
    r, t, b = [Path(p)/'results' for p in roots]
    return {'D-routing-09': routing(r), 'D-temporal-09': temporal(t),
            'B-depth-09': depth_all(b)}


if __name__ == '__main__':
    if len(sys.argv) != 4 or not __debug__:
        raise SystemExit('python3 recheck.py ROUTING TEMPORAL DEPTH')
    print(json.dumps(recalc(sys.argv[1:]), indent=2, allow_nan=False))
