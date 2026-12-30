"""D-routing-06. External replication of the uncalibrated switch in D-routing-05."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
FIFTH = Path(os.environ.get("IPVP_ROUTING5", HERE.parent / "D-routing-05-20261229"))
sys.path.insert(0, str(FIFTH))
import route5 as prior
from score05 import match, passes, count, take, EPS, KINDS

v = prior.v
SERIES = (8100001, 8200001, 8300001)
LIVES, BLOCK = 56, 14
MODES = ('U', 'C', 'V', 'D', 'R', 'J', 'S')
COLS = (7, 0, 1, 2, 3, 4, 5)
OVER = np.array([15062, 15062, 14662, 14860, 0, 12288, 12288])
RATES = (0., .003, .012)
FIELDS = ('seeds', 'joint_weights', 'center', 'scale', 'weights', 'split',
          'sizes', 'table', 'kind', 'mse', 'cost', 'ids', 'strict', 'active')


def verify_sources():
    prior.verify_sources()
    for line in (HERE / 'sources.sha256').read_text().splitlines():
        sha, name = line.split('  ')
        assert hashlib.sha256((FIFTH / name).read_bytes()).hexdigest() == sha


def deploy(book, x, y, ranker, model, rate):
    """One real search. Compute only V and the four sign scores, no lookup table."""
    if x.shape != (48, 4) or y.shape != (48, 2):
        raise ValueError('Only the observed 48 pairs may be used')
    w = v.Window(book, x, y)
    ids, vector = v.suggestions(w, ranker)
    h = model.embed(vector[None])
    valid = prior.d.changed(ids)
    old = (h @ model.weights)[0] * valid
    probability = (h @ model.split[:, [2,3,6,7]]).reshape(2, 2)
    probability = np.clip(probability, 0., 1.) * valid[:, None]
    probability /= np.maximum(1., probability.sum(1, keepdims=True))
    cost = v.prices(book, ids)
    base = v.select(np.r_[0., old], cost, rate)
    gains = prior.gains(probability, model.sizes) - rate*cost/1e6
    alt, delta = prior.challenge(gains, base, np.sort(ids, axis=1))
    pick = alt if delta > prior.MARGIN else base
    graph, _, _, computed = w.search(ids[pick].tolist())
    assert computed == cost[pick]
    return pick, alt, graph, computed


def hash_full(full):
    h = hashlib.sha256()
    for key in sorted(full):
        a = np.ascontiguousarray(full[key])
        h.update(repr((key, a.shape, a.dtype.str)).encode('ascii'))
        h.update(a.tobytes())
    return np.frombuffer(h.digest(), dtype=np.uint8)


def compact(full):
    # The former uncalibrated arm itself supplies every observed choice.
    out = {k: full[k] for k in FIELDS}
    out['full_digest'] = hash_full(full)
    out['inputs'] = np.stack([np.frombuffer(bytes.fromhex(str(x)), np.uint8)
                              for x in [full['joint_hash'], *full['pool_hash'], *full['hash']]])
    out['decision'] = np.take(full['decision'], COLS, axis=-1)
    p = full['prob'] * full['sizes']
    score = np.concatenate((np.zeros((*p.shape[:2], 1)), p[..., 0]-p[..., 1]), axis=-1)
    ids = np.sort(full['ids'])
    raw_candidates = []
    for j, rate in enumerate(RATES):
        base = out['decision'][..., j, 2]
        net = score-rate*full['cost']/1e6
        origin = np.take_along_axis(ids, base[..., None, None], axis=-2)
        eligible = (origin != ids).any(-1)
        alt = np.where(eligible.any(-1), np.where(eligible, net, -np.inf).argmax(-1), base)
        delta = take(net, alt)-take(net, base)
        np.testing.assert_array_equal(out['decision'][..., j, 0],
                                      np.where(delta > prior.MARGIN, alt, base))
        raw_candidates.append(alt)
    out['candidate'] = np.stack(raw_candidates, axis=-1).astype('int8')
    return out


def reporter(n):
    assert n % 3 == 0
    m = n // 3
    draws = v.rng(SERIES[0], 961).integers(m, size=(20000, 3, m))
    draws += m*np.arange(3)[None, :, None]
    def report(gain):
        paired = gain.reshape(n, -1).mean(1)
        means = paired.reshape(3, m).mean(1)
        ci = np.percentile(paired[draws].mean((1, 2)), [2.5, 97.5])
        return dict(mean=float(paired.mean()), by_series=means.tolist(),
                    wins=int((means > 0).sum()), ci95=ci.tolist())
    return report


def panel(z, t, report):
    rate = RATES[t]
    kind, mse, cost = (z[k] for k in ('kind', 'mse', 'cost'))
    pair = kind == 1
    picks = z['decision'][..., t, :]
    sel, base = picks[..., 0], picks[..., 2]
    alt = z['candidate'][..., t]
    fraction, best, groups = match(kind, cost, mse, base, alt, sel)
    switched = (sel != base) & pair
    moved = switched & (fraction > 0) & (fraction < 1)
    err = np.take_along_axis(mse, picks, axis=-1)
    price = (np.take_along_axis(cost, picks, axis=-1)+OVER)*rate/1.e6
    loss = err+price
    policies = {}
    for j, key in enumerate(MODES):
        policies[key] = dict(net_pair=float(loss[..., j][pair].mean()),
            net_all=float(loss[..., j].mean()),
            mse={name: float(err[..., j][kind == i].mean()) for i, name in enumerate(KINDS)},
            fee_pair=float(price[..., j][pair].mean()), overhead=int(OVER[j]),
            strict=int(take(z['strict'], picks[..., j])[pair].sum()),
            routes=np.bincount(picks[..., j][pair], minlength=3).tolist())
    net = mse+rate*(cost+OVER[0])/1e6
    current, proposed = take(net, base), take(net, alt)
    matched = (1.-fraction)*current + fraction*proposed
    optimal = np.where(best, proposed, current)
    assert optimal[pair].mean() <= min(matched[pair].mean(), loss[..., 0][pair].mean())+1.e-14
    def vs_U(x):
        return report((x-loss[..., 0])[pair])
    gains = {key: vs_U(loss[..., j]) for j, key in enumerate(MODES) if j}
    gains['permutation'] = vs_U(matched)
    diff = err[..., 2]-err[..., 0]
    saved = price[..., 2]-price[..., 0]
    effects = dict(pairs=int(pair.sum()), eligible=int(((base != alt) & pair).sum()),
            switched=int(switched.sum()), movable=int(moved.sum()), **groups,
            moved_effective=int(((np.abs(diff) > EPS) & moved).sum()),
            mse_switch=count(diff[switched]), mse_movable_switch=count(diff[moved]),
            mse_gain_vs_V=report(diff[pair]), fee_saved_vs_V=report(saved[pair]),
            net_switch=count((loss[..., 2]-loss[..., 0])[switched]))
    bounds = {}
    for key, x in [('permutation',matched), ('fixed_budget',optimal),
                   ('one_candidate',np.minimum(current, proposed)), ('all_routes',net.min(-1))]:
        bounds[key] = dict(net=float(x[pair].mean()), gain_vs_V=report((loss[..., 2]-x)[pair]))
    return dict(rate=rate, policies=policies, gains=gains, effects=effects, bounds=bounds)


def aggregate(z):
    n = len(z['kind'])
    assert len(np.unique(z['seeds'])) == 9*n
    for a in z.values():
        if a.dtype.kind == 'f':
            assert np.isfinite(a).all()
    assert all(((z['kind'] == i).sum(-1) == cnt).all() for i, cnt in enumerate((24,24,12,12)))
    report = reporter(n)
    panels = [panel(z, t, report) for t in range(3)]
    p = panels[1]
    checks = {name: passes(p['gains'][name]) for name in ('C','V','D')}
    transfer = all(checks.values())
    timing = dict(net_vs_permutation=passes(p['gains']['permutation']),
                  movable_at_least_30=p['effects']['movable'] >= 30,
                  effective_at_least_10=p['effects']['moved_effective'] >= 10)
    practical = {name: passes(p['gains'][name]) for name in ('R','J','S')}
    practical['transfer'] = transfer
    for label in KINDS:
        a = p['policies']
        practical['mse_'+label] = a['U']['mse'][label] <= 1.05*a['R']['mse'][label]
    return dict(transfer=transfer, timing=all(timing.values()), practical=all(practical.values()),
                passed=all(timing.values()) and all(practical.values()),
                criteria_transfer=checks, criteria_timing=timing, criteria_policy=practical,
                panels=panels)


def files(folder):
    for series in SERIES:
        for i in range(0, LIVES, BLOCK):
            yield series, i, folder / f'{series}_{i:02d}.npz'


def read(folder):
    blocks = []
    for _, _, path in files(folder):
        with np.load(path, allow_pickle=False) as z:
            blocks.append(dict(z))
    return {k: np.concatenate([z[k] for z in blocks]) for k in blocks[0]}


def run(folder, verify):
    if not __debug__:
        raise RuntimeError('Assertions required')
    verify_sources()
    if not verify:
        folder.mkdir(exist_ok=False)
    for s, i, path in files(folder):
        block = v.stack([compact(prior.life(s, j)) for j in range(i, i+BLOCK)])
        if verify:
            with np.load(path, allow_pickle=False) as stored:
                assert set(block) == set(stored.files)
                for k, a in block.items():
                    np.testing.assert_array_equal(a, stored[k], strict=True, err_msg=k)
        else:
            with path.open('xb') as f:
                np.savez_compressed(f, **block)
        print(s, i, len(block), 'arrays', flush=True)
    stats = aggregate(read(folder))
    body = json.dumps(stats, indent=2, allow_nan=False)+'\n'
    path = folder / 'summary.json'
    if verify:
        assert path.read_text() == body
        print('Exact replay matched all arrays and summary.json')
    else:
        with path.open('x') as out:
            out.write(body)
    print(stats['criteria_transfer'], stats['criteria_timing'], stats['criteria_policy'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    run(args.folder, args.verify)
