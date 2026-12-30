"""Trajectory-level comparisons, conditional permutation means and upper limits."""
import numpy as np
from route4 import changed, take, EPS, KINDS, RATES, v

SERIES = (7100001, 7200001, 7300001)
LIVES, BLOCK = 16, 8
MARGIN = .00025
MODES = ('C', 'V', 'D', 'R', 'J', 'S', 'cheap', 'uncalibrated', 'no_margin')
OVER = np.array([15062, 14662, 14860, 0, 12288, 12288, 12288, 15062, 15062])


def match(kind, cost, mse, base, candidate, selected):
    """Shuffle the switch flags within equal-price, equal-direction strata.

    Every group is independent of every other group. Exact loss expectations
    need only the marginal probability m/n, not explicit random permutations.
    """
    assert ((selected == candidate) | (selected == base)).all()
    switch = selected != base
    delta = take(cost, candidate) - take(cost, base)
    gain = take(mse, base) - take(mse, candidate)
    life = np.broadcast_to(np.arange(len(kind))[:, None, None], kind.shape)
    keys = np.stack([life, kind, base, candidate, delta], axis=-1).reshape(-1, 5)
    _, group = np.unique(keys, axis=0, return_inverse=True)
    group = group.ravel()
    total = np.bincount(group)
    counts = np.bincount(group, weights=switch.ravel()).astype(int)
    fraction = (counts / total)[group].reshape(switch.shape)
    movable = (fraction > 0) & (fraction < 1)
    # Minimum attainable loss with fixed counts: switch largest gain first.
    order = np.lexsort((-gain.ravel(), group))
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order)) - np.repeat(total.cumsum() - total, total)
    oracle = (rank < counts[group]).reshape(switch.shape)
    assert np.array_equal(np.bincount(group, weights=oracle.ravel()), counts)
    assert np.array_equal((delta * oracle).sum((1, 2)), (delta * switch).sum((1, 2)))
    np.testing.assert_allclose((delta * fraction).sum((1, 2)), (delta * switch).sum((1, 2)),
                               rtol=0, atol=1e-7)
    lows, highs = np.full(len(total), np.inf), np.full(len(total), -np.inf)
    np.minimum.at(lows, group, gain.ravel())
    np.maximum.at(highs, group, gain.ravel())
    mixed = np.unique(group[(movable & (kind == 1)).ravel()])
    varying = mixed[highs[mixed] - lows[mixed] > EPS]
    return fraction, oracle, dict(mixed_groups=len(mixed), variable_groups=len(varying))


def paired_reporter(n):
    assert n % 3 == 0
    m = n // 3
    draws = v.rng(SERIES[0], 951).integers(m, size=(20000, 3, m))
    draws = (draws + np.arange(3)[None, :, None] * m).reshape(-1, n)

    def report(gain):
        paired = gain.reshape(n, -1).mean(1)
        means = paired.reshape(3, m).mean(1)
        return dict(mean=float(paired.mean()), by_series=means.tolist(),
                    wins=int((means > 0).sum()),
                    ci95=np.percentile(paired[draws].mean(1), [2.5, 97.5]).tolist())
    return report


def passes(rec):
    return bool(rec['ci95'][0] > 0 and rec['wins'] >= 2)


def probability_checks(z, pair):
    valid = changed(z['ids'][pair])
    raw = z['prob'][pair]
    tables = np.repeat(z['table'], int(pair.sum()) // len(pair), axis=0)
    bins = np.searchsorted([.025, .10, .25], raw, side='right')
    p = np.take_along_axis(tables, bins[..., None], axis=-1)[..., 0]
    p /= np.maximum(1., p.sum(-1, keepdims=True))
    delta = z['mse'][pair][:, :1] - z['mse'][pair][:, 1:]
    out = {'distinct_lists': int(valid.sum()), 'total_lists': int(valid.size)}
    for j, name in enumerate(('benefit', 'harm')):
        event = ((1-2*j)*delta > EPS)
        label = event[valid]
        measures = {}
        for tag, a in [('raw', raw), ('calibrated', p)]:
            x = a[..., j][valid]
            measures[tag] = dict(predicted=float(x.mean()), brier=float(((x-label)**2).mean()))
        out[name] = dict(events=int(label.sum()), pairs=int(event.any(1).sum()),
                         frequency=float(label.mean()), **measures)
    return out


def count(delta):
    return dict(better=int((delta > EPS).sum()), worse=int((delta < -EPS).sum()),
                tied=int((np.abs(delta) <= EPS).sum()))


def panel(z, t, rate, report):
    kind, mse, cost = z['kind'], z['mse'], z['cost']
    pair = kind == 1
    choices = z['decision'][..., t, :]
    selected, base = choices[..., 0], choices[..., 1]
    candidate = z['candidate'][..., t]
    fraction, oracle, groups = match(kind, cost, mse, base, candidate, selected)
    movable = (fraction > 0) & (fraction < 1)
    switch = selected != base
    errors, charge, losses, policies = {}, {}, {}, {}
    for a, name in enumerate(MODES):
        idx = choices[..., a]
        err = errors[name] = take(mse, idx)
        fee = charge[name] = rate * (take(cost, idx) + OVER[a]) / 1e6
        net = err + fee
        losses[name] = net[pair]
        policies[name] = dict(net_pair=float(net[pair].mean()), net_all=float(net.mean()),
                  mse={tag: float(err[kind == j].mean()) for j, tag in enumerate(KINDS)},
                  fee_pair=float(fee[pair].mean()), overhead=int(OVER[a]),
                  routes=np.bincount(idx[pair], minlength=3).tolist(),
                  strict=int(take(z['strict'], idx)[pair].sum()),
                  vs_V=count((errors['V']-err)[pair]) if 'V' in errors else None,
                  vs_R=count((mse[..., 0]-err)[pair]))
    diff = errors['V'] - errors['C']
    policies['C']['vs_V'] = count(diff[pair])
    eligible = pair & (candidate != base)
    exposed = pair & switch
    moved = exposed & movable
    net = mse + rate * (cost + OVER[0]) / 1e6
    baseline, proposed = take(net, base), take(net, candidate)
    selectable = np.minimum(baseline, proposed)
    permuted = (1 - fraction) * baseline + fraction * proposed
    fixed = np.where(oracle, proposed, baseline)
    losses['permutation'] = permuted[pair]
    bounds = {}
    for key, value in [('all_routes', net.min(-1)), ('one_candidate', selectable),
                       ('fixed_budget', fixed), ('permutation', permuted),
                       ('selected', take(net, selected))]:
        outcome = value[pair]
        bounds[key] = dict(net=float(outcome.mean()), gain_vs_V=report(losses['V']-outcome))
    assert np.mean(fixed[pair]) <= min(np.mean(losses['C']), np.mean(permuted[pair])) + 1e-14
    assert (selectable <= fixed + 1e-14).all()
    gains = {key: report(value - losses['C']) for key, value in losses.items() if key != 'C'}
    effects = dict(pairs=int(pair.sum()), eligible=int(eligible.sum()), switched=int(exposed.sum()),
            movable=int(moved.sum()), moved_effective=int(((abs(diff) > EPS) & moved).sum()),
            movable_windows=int((movable & pair).sum()), **groups,
            mse_switch=count(diff[exposed]),
            mse_movable_switch=count(diff[moved]),
            net_switch=count((losses['V'] - losses['C'])[exposed[pair]]),
            search_net_switch=count((baseline - proposed)[exposed]),
            possible_mse_vs_V=int(((errors['V'] - mse.min(-1))[pair] > EPS).sum()),
            possible_net_vs_V=int(((losses['V'] - net.min(-1)[pair]) > EPS).sum()),
            candidate_mse_vs_V=int(((errors['V'] - take(mse, candidate))[pair] > EPS).sum()),
            candidate_net_vs_V=int(((losses['V'] - proposed[pair]) > EPS).sum()),
            mse_gain_vs_V=report(diff[pair]),
            fee_saved_vs_V=report((charge['V'] - charge['C'])[pair]),
            mse_gain_vs_permutation=report((errors['V'] + fraction * (
                take(mse, candidate) - errors['V']) - errors['C'])[pair]))
    np.testing.assert_allclose(gains['permutation']['mean'],
                               effects['mse_gain_vs_permutation']['mean'], atol=1e-14, rtol=0)
    return dict(rate=rate, policies=policies, gains=gains, effects=effects, bounds=bounds)


def aggregate(z):
    n = len(z['seeds'])
    k = z['kind']
    assert len(np.unique(z['seeds'])) == 9 * n
    for a in z.values():
        if a.dtype.kind == 'f':
            assert np.isfinite(a).all()
    assert all(((k == i).sum(-1) == cnt).all() for i, cnt in enumerate((24, 24, 12, 12)))
    report = paired_reporter(n)
    panels = [panel(z, j, rate, report) for j, rate in enumerate(RATES)]
    main = panels[1]
    checks = dict(net_vs_permutation=passes(main['gains']['permutation']),
                  movable_at_least_30=main['effects']['movable'] >= 30,
                  effective_at_least_10=main['effects']['moved_effective'] >= 10)
    tests = {'net_vs_'+name: passes(main['gains'][name]) for name in ('V', 'D', 'R', 'J', 'S')}
    for label in KINDS:
        p = main['policies']
        tests['mse_'+label] = p['C']['mse'][label] <= 1.05 * p['R']['mse'][label]
    return dict(timing=all(checks.values()), practical=all(tests.values()),
                passed=all(checks.values()) and all(tests.values()),
                criteria_timing=checks, criteria_policy=tests,
                calibration=probability_checks(z, k == 1), panels=panels)
