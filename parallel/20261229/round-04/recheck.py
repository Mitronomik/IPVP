"""Rebuild cross-study estimates from evaluation records only, without PyTorch."""
import json
from pathlib import Path
import sys
import numpy as np


def interval(values):
    """Two-sided 95% Student interval on independent units, no row pooling."""
    v = np.asarray(values, dtype=float)
    assert len(v) == 13
    t = 2.178813
    assert np.isfinite(v).all()
    m = float(v.mean())
    h = float(t*v.std(ddof=1)/np.sqrt(len(v)))
    return dict(mean=m, low=m-h, high=m+h)


def summarize(rows):
    assert all(r.keys() == rows[0].keys() for r in rows)
    return {k: interval([r[k] for r in rows]) for k in rows[0]}


def posterior(history):
    """Phase distribution from observed bits and queried sites, before purchase.

    The probing policy uses only past observations and its own randomization.
    The likelihood of the observed choices cancels across latent hypotheses.
    Marginalize 4 stable paths and 5 x 4 x 3 shifted paths for each record.
    """
    assert history.ndim == 2 and history.shape[1] == 12
    assert np.all((0 <= history) & (history < 8))
    x = history[..., None]
    p = np.where(x % 4 == np.arange(4), .8, .03)
    like = np.where(x // 4 == 1, p, 1-p)
    mass = (.5/4)*like.prod(1)
    different = 1-np.eye(4)
    for t in range(6, 11):
        before = like[:, :t].prod(1)
        after = like[:, t:].prod(1)
        mass += (.1/12)*(before @ different)*after
    return mass / mass.sum(1, keepdims=True)


def temporal(root):
    rows, lines, totals = [], [], np.zeros(3, dtype=int)
    for seed in range(840301, 840314):
        with np.load(root/f'events_{seed}.npz', allow_pickle=False) as z:
            long, recent = z['long'], z['recent']
            agree = long == recent
            actions, checks = z['actions'], z['checks']
            net = actions[:, 0]
            idx = np.arange(len(net))
            assert len(net) == 16384
            assert np.array_equal(net, checks[idx, agree.astype(int)])
            p = posterior(z['history'])[idx, long]
            bayes = p < .70
            right = long == z['phase']
            sensor, truth = z['sensor'], z['phase']
            hit = sensor == truth

        wrong_agree, true_agree = agree & ~right, agree & right
        totals += [len(net), wrong_agree.sum(), true_agree.sum()]
        score = lambda q: np.where(q, hit, right) - .15*q
        gain = score(net) - right
        metrics = {}
        for label, q in [('net', net), ('bayes', bayes)]:
            for subset, mask in [('agree', agree), ('all', np.ones_like(net))]:
                name = label+'_'+subset+'_'
                metrics[name+'rate'] = q[mask].mean()
                metrics[name+'accuracy'] = np.where(q, hit, right)[mask].mean()
                metrics[name+'reward'] = score(q)[mask].mean()
                metrics[name+'gain_keep'] = (score(q)-right)[mask].mean()
                metrics[name+'expected_gain_keep'] = (q*(.7-p))[mask].mean()
            metrics[label+'_false_request'] = q[wrong_agree].mean()
            metrics[label+'_true_request'] = q[true_agree].mean()

        # Conditional on the agent's purchase count, random placement in agreement.
        decision_value = hit.astype(float) - .15 - right
        random_gain = net[agree].mean()*decision_value[agree].mean()
        ids = np.flatnonzero(net & agree)
        perm_loss = (hit[ids].sum() - (np.roll(sensor[ids], 1) == truth[ids]).sum())/agree.sum()
        message = checks[:, 0].astype(int) - checks[:, 1]
        metrics.update(agree_keep=right[agree].mean(),
                       agree_mean_p=p[agree].mean(),
                       agree_bayes_minus_net=(score(bayes)-score(net))[agree].mean(),
                       agree_expected_regret=((bayes.astype(float)-net)*(.70-p))[agree].mean(),
                       agree_excess_rate=(net & ~bayes)[agree].mean(),
                       agree_missed_rate=(~net & bayes)[agree].mean(),
                       agree_excess_loss=((net & ~bayes)*(p-.70))[agree].mean(),
                       agree_missed_loss=((~net & bayes)*(.70-p))[agree].mean(),
                       agree_disagreement_with_bayes=(net != bayes)[agree].mean(),
                       agree_gain_always=gain[agree].mean()-decision_value[agree].mean(),
                       agree_gain_random=gain[agree].mean()-random_gain,
                       agree_gain_permuted=perm_loss,
                       all_gain_ablated=(score(net)-score(actions[:, 4])).mean(),
                       all_gain_rule=(score(net)-score(actions[:, 5])).mean(),
                       force_conflict_minus_agree_wrong=message[~right].mean(),
                       force_conflict_minus_agree_correct=message[right].mean())
        assert np.isclose(metrics['agree_expected_regret'],
                          metrics['agree_excess_loss'] + metrics['agree_missed_loss'])
        fa, ta = metrics['net_false_request'], metrics['net_true_request']
        passed = (min(wrong_agree.sum(), true_agree.sum()) >= 300 and fa >= .5 and
                  ta <= .2 and fa-ta >= .3 and metrics['agree_gain_permuted'] >= .03 and
                  min(metrics['net_agree_gain_keep'], metrics['agree_gain_always'],
                      metrics['agree_gain_random']) >= .02)
        rows.append(metrics)
        lines.append(dict(seed=seed, passed=bool(passed), **metrics))
    return dict(observations=int(totals[0]), false_agreement=int(totals[1]),
                true_agreement=int(totals[2]), passing=sum(r['passed'] for r in lines),
                estimates=summarize(rows), lines=lines)


def depth(root, panel):
    prefix = panel+'_'
    lines, failed = [], []
    n = 8192 if panel == 'base' else 4096
    for seed in range(44001, 44014):
        with np.load(root/f'line{seed}.npz', allow_pickle=False) as z:
            p = z[prefix+'p'].astype(float)
            y = z[prefix+'y']
            picks = z[prefix+'choices']
            offer = z[prefix+'variants']
            random = z[prefix+'random']
            fake = z[prefix+'placebo'].astype(float)
        assert p.shape == (n, 3) and picks.shape == (n, 9)
        assert np.all((0 <= picks) & (picks <= 2))
        u = .25 - (p - y[:, None])**2 - np.array([.01, .02, .02])
        scores = np.take_along_axis(u, picks, axis=1)
        bet = picks[:, 0]
        stop, compute, info = (bet == i for i in range(3))
        assert compute.any() and info.any()
        means = scores.mean(0)
        delta = means[0]-means
        r = dict(stop=stop.mean(), compute=compute.mean(), measure=info.mean(),
                 rule_pay=(picks[:, 1] > 0).mean(), net=means[0], rule=means[1],
                 vs_rule=delta[1], vs_no_C=delta[5], vs_no_I=delta[6],
                 vs_shuffled=means[0]-random.mean(),
                 measure_one=(offer[:, 0] == 2).mean(), measure_three=(offer[:, 1] == 2).mean(),
                 I_over_C=(u[info, 2]-u[info, 1]).mean(),
                 C_over_I=(u[compute, 1]-u[compute, 2]).mean(),
                 I_over_fake=((fake[info]-y[info])**2 - (p[info, 2]-y[info])**2).mean())
        r['offer_effect'] = r['measure_three']-r['measure_one']
        r['excess_payment'] = .01*(1-r['stop']-r['rule_pay'])
        r['unpriced_vs_rule'] = r['vs_rule'] + r['excess_payment']
        lines.append(r)
        thresholds = dict(stop=.10, compute=.10, measure=.10, offer_effect=.05,
                          I_over_C=.010, C_over_I=.010, I_over_fake=.020,
                          vs_shuffled=.005, vs_no_C=.002, vs_no_I=.002)
        below = {k: r[k] for k, v in thresholds.items() if r[k] < v}
        if below:
            failed.append(dict(seed=seed, below=below))
    return dict(observations=len(lines)*n, passing=len(lines)-len(failed),
                failed=failed, estimates=summarize(lines))


def routing(root):
    columns = ('kind', 'mse', 'cost', 'heads', 'prior', 'placebo', 'decision')
    data = {k: [] for k in columns}
    for seed in (6100001, 6200001, 6300001):
        for part in ('00', '04', '08'):
            with np.load(root/f'{seed}_{part}.npz', allow_pickle=False) as z:
                for k in columns:
                    data[k].append(z[k])
    z = {k: np.concatenate(v, axis=0) for k, v in data.items()}
    paired = z['kind'] == 1
    assert paired.shape == (36, 4, 72) and np.all(paired.sum((1, 2)) == 96)
    rng = np.random.default_rng([6100001, 941])
    draws = rng.integers(12, size=(20000, 3, 12)) + np.arange(3)[None, :, None]*12

    def clustered(values):
        units = values.reshape(36, -1).mean(1)
        low, high = np.percentile(units[draws].mean((1, 2)), [2.5, 97.5])
        return dict(mean=units.mean(), low=low, high=high,
                    series=units.reshape(3, 12).mean(1).tolist())

    errors = z['mse'][paired]
    costs = z['cost'][paired]
    delta = errors[:, :1]-errors[:, 1:]
    targets = np.stack((delta > 1e-10, delta < -1e-10), axis=2)
    probs = z['heads'][paired][:, :, 2:]
    loss = (probs-targets)**2
    sign = {}
    for j, name in enumerate(('benefit', 'harm')):
        base = (z['prior'][paired][:, :, j+2]-targets[:, :, j])**2
        placebo = (z['placebo'][paired][:, :, j+2]-targets[:, :, j])**2
        d = loss[:, :, j]
        sign[name] = dict(pairs=int(targets[:, :, j].any(1).sum()),
                          events=int(targets[:, :, j].sum()), brier=d.mean(),
                          prior=base.mean(), improvement=1-d.mean()/base.mean(),
                          vs_prior=clustered(base-d), vs_shuffled=clustered(placebo-d))
    tied = (probs.mean(2, keepdims=True)-targets)**2
    decision = z['decision'][paired][:, 1, :]
    overhead = np.array([14860, 14662, 0, 12288, 12288, 12288, 14860, 14662, 14662])
    selected = np.take_along_axis(errors, decision, axis=1)
    price = np.take_along_axis(costs, decision, axis=1) + overhead
    net = selected + price * .003/1e6
    controls = ('V', 'R', 'J', 'S', 'cheap', 'shuffled', 'benefit', 'safety')
    return dict(observations=paired.size, pairs=int(paired.sum()), signs=sign,
                direction=clustered(tied-loss), tariff=.003,
                paired_net_gain={k: clustered(net[:, i]-net[:, 0])
                                 for i, k in enumerate(controls, start=1)},
                different_decisions_vs_V=int((decision[:, 0] != decision[:, 1]).sum()),
                different_mse_vs_V=int((abs(selected[:, 0]-selected[:, 1]) > 1e-10).sum()),
                improved_vs_R=int((errors[:, 0]-selected[:, 0] > 1e-10).sum()),
                worsened_vs_R=int((selected[:, 0]-errors[:, 0] > 1e-10).sum()))


def recalc(roots):
    r, t, b = [Path(p)/'results' for p in roots]
    return {'D-routing-04': routing(r), 'D-temporal-04': temporal(t),
            'B-depth-04': {k: depth(b, k) for k in ('base', 'new')}}


if __name__ == '__main__':
    if len(sys.argv) != 4 or not __debug__:
        raise SystemExit('python3 recheck.py ROUTING TEMPORAL DEPTH')
    print(json.dumps(recalc(sys.argv[1:]), indent=2, allow_nan=False))
