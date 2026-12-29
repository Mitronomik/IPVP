"""Descriptive audit of saved round-08 and round-11 arrays. No fitting or new world draws."""
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / 'round-11'
if not PREV.exists():
    PREV = HERE.parent / 'index11'
sys.path.insert(0, str(PREV))
import verify as v


def count(a):
    return int(np.count_nonzero(a))


def temporal(path):
    # Strong signal. Same recipient history for net and the one-step substitution.
    tally = np.zeros(8, dtype=int)
    for k in range(911101, 911114):
        for seed in [k, k+20000]:
            with np.load(path / f'events_{seed}.npz', allow_pickle=False) as z:
                t = np.arange(192) - z['S'][:, None]
                mask = (t >= 16) & (t < 28)
                paid = mask & z['buy'].astype(bool)
                stable, single = z['width'][0]
                changed = paid & (stable != single)
                a, b = z['action'][0, 1, [0, 5]]
                switched = paid & (a != b)
                assert not np.any(switched & ~changed)
                use = switched & (z['confidence'] < .75)
                different = use & (z['A'][0] != z['B'][0])
                outcome = use & ((z['A'][0] == z['phase']) != (z['B'][0] == z['phase']))
                assert not np.any(outcome & ~different)
                correct = np.where(a == (1-z['start'][:, None]), z['A'][0], z['B'][0]) == z['phase']
                tally += list(map(count, (mask, paid, changed, switched, use, different,
                                         outcome & correct, outcome & ~correct)))
    assert tuple(tally[[0, 1, 6, 7]]) == (19968, 9984, 289, 178)
    return dict(zip(('steps', 'paid', 'different_width', 'different_address',
                     'different_address_advice_used', 'different_answer', 'fixed', 'spoiled'), tally.tolist()))


def depth(path):
    # Two horizons per history. Individual realized differences are not expected returns.
    groups = {w: [] for w in ('base', 'held')}
    for seed in range(51001, 51014):
        with np.load(path / f'line{seed}.npz', allow_pickle=False) as z:
            gain = (z['probe'][..., None] + z['future']) / [256, 4224]
            for i, world in enumerate(groups):
                groups[world].append((z['score'][i] > 0, gain[i]))
    out = {}
    for w, values in groups.items():
        call, g = map(np.stack, zip(*values))
        assert call.shape == g.shape == (13, 48, 2)
        for i, h in enumerate((128, 4096)):
            c, delta = call[..., i], g[..., i]
            strata = c.mean(1, keepdims=True)
            out[f'{w}_{h}'] = dict(
                cases=int(c.size), bought=count(c), realized_positive_bought=count(c & (delta > 0)),
                realized_negative_bought=count(c & (delta < 0)),
                realized_positive_skipped=count((~c) & (delta > 0)),
                realized_equal_bought=count(c & (delta == 0)),
                probe_batches_all_equal_lines=count((strata == 0) | (strata == 1)),
                net=float(np.mean(c*delta)), within=float(np.mean((c-strata)*delta)))
    for field in ('net', 'within'):
        out['mean_'+field] = float(np.mean([out[f'{w}_{h}'][field] for w in groups for h in (128, 4096)]))
    assert round(out['mean_net']*1e6) == -182 and round(out['mean_within']*1e6, 2) == 4.48
    return out


def routing(path, old=False):
    # candidate is the best distinct menu considered by H before its margin test.
    sections = []
    series_ids = (10100001, 10200001, 10300001) if old else (40100001, 41100001, 42100001)
    for series in series_ids:
        for start in range(0, 56 if old else 112, 8):
            with np.load(path / f'{series}_{start:02d}.npz', allow_pickle=False) as z:
                pair = z['kind'] == 1
                assert np.all(pair.sum(axis=(1, 2)) == 96)
                if old:  # tariff 0.003 in column 1
                    h, base = z['decision'][pair][:, 1, [4, 5]].T
                    alt = z['candidate'][pair][:, 1]
                else:
                    h, base = z['decision'][pair][:, [8, 9]].T
                    alt = z['candidate'][pair]
                idx = np.arange(len(alt))
                menus = np.sort(z['ids'][pair], axis=-1)
                distinct = (menus != menus[idx, base, None, :]).any(-1).any(-1)
                assert np.array_equal(alt != base, distinct)
                assert np.all((h == base) | (h == alt))
                mse = z['mse'][pair]
                diff = mse[idx, alt] - mse[idx, base]
                sections.append((distinct, h != base, diff, z['q'][pair], z['q0'][pair]))
    eligible, yes, delta, q, q0 = map(np.concatenate, zip(*sections))
    changed = np.abs(delta) > 1e-10
    loss = delta > 1e-10
    focus = yes & changed
    out = dict(pair_windows=int(len(yes)), no_candidate=count(~eligible))
    for name, mask in [('accepted', yes), ('rejected', eligible & ~yes)]:
        out[name] = dict(total=count(mask), better=count(mask & (delta < -1e-10)),
                         worse=count(mask & loss), unchanged=count(mask & ~changed))
    assert not np.any(yes & ~eligible)
    if old:
        assert len(yes) == 16128 and count(eligible) == 7967 and count(changed) == 586
    else:
        assert len(yes) == 32256
        assert out['accepted'] == dict(total=4268, better=144, worse=139, unchanged=3985)
    predictions = [('model', q), ('frequency', q0), ('half', np.full(len(q), .5))]
    def score(subset):
        return {name: float(np.mean((pred[subset]-loss[subset])**2)) for name, pred in predictions}
    out['brier_accepted_changed'] = score(focus)
    # Round 11 did not log rejected forecasts. Zeros are sentinels, never predictions.
    if old:
        out['brier_all_candidates_changed'] = score(eligible & changed)
        out['brier_rejected_changed'] = score(~yes & eligible & changed)
    else:
        assert not np.any(q[~yes])
    return out


def audit(args):
    if len(args) not in (0, 4) or not __debug__:
        raise SystemExit('python3 -B audit.py [ROUTE11 TIME11 DEPTH11 ROUTE8]')
    info = json.loads((PREV/'studies.json').read_text())
    early = PREV.parent / ("round-08" if PREV.name=="round-11" else "index8")
    info.append(json.loads((early/"studies.json").read_text())[0])
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        for i, fn in enumerate((routing, temporal, depth, lambda root: routing(root, old=True))):
            item = info[i]
            assert item['id'] == ['D-routing-11', 'D-temporal-11', 'B-depth-11', 'D-routing-08'][i]
            dest = Path(tmp)/item['id']
            read = v.local(Path(args[i])) if args else v.git(item['report'], item['folder'])
            n = v.check(read, item['manifest_sha256'], dest)
            assert n + 1 == item['files']
            out[item['id']] = fn(dest/'results')
    return out


if __name__ == '__main__':
    print(json.dumps(audit(sys.argv[1:]), ensure_ascii=False, indent=2, allow_nan=False))
