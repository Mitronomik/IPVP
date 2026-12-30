"""Recompute the paired diagnostic from archived arrays, with 48 independent lines."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import t


PRICE = 0.0005 / 1e6
COLUMNS = 'error mac available ask admit accepted gain end forecast old'.split()


def require(condition, label):
    if not np.all(condition):
        raise ValueError('Life-H14 paired: ' + label)


def compare(actual, expected, path='summary'):
    require(type(actual) is type(expected), path)
    if isinstance(expected, dict):
        require(actual.keys() == expected.keys(), path)
        for key in expected:
            compare(actual[key], expected[key], path + '.' + key)
    elif isinstance(expected, float):
        require(abs(actual - expected) <= 1e-14, path)
    else:
        require(actual == expected, path)


def ci(values):
    a = np.array(values)
    require(a.shape == (48,), 'independent lines')
    mean = float(a.mean())
    radius = float(t.isf(.025, 47) * np.linalg.norm(a - mean) / np.sqrt(47 * 48))
    return dict(mean=mean, low=mean-radius, high=mean+radius, positive=int(np.count_nonzero(a > 0)))


def history_ok(prior):
    return all(r[1] == 1 and r[2] == 0 and r[13] - r[14] < PRICE * r[8] for r in prior)


def segment(a, start):
    require(np.isfinite(a).all(), 'nonfinite entries')
    for idx, x in enumerate(a):
        err, mac, can, ask, admit, taken, gain, end, pred, old = x.T
        require(np.isin(x[:, 2:6], (0,1)), 'flags')
        require((mac > 0) & (mac <= 3400000) & (mac == np.floor(mac)), 'MAC')
        require((err >= 0) & (old >= 0), 'MSE')
        width = np.r_[start, end[:-1]]
        require(np.isin(end, (3,6,9,12)) & (end == width + 3*taken), 'width')
        require((can == (width < 12)) & (ask <= can) & (admit <= can), 'availability')
        require(taken == ask * admit, 'acceptance')
        require(gain[can == 0] == 0, 'gain at ceiling')
        require(gain[admit == 0] <= 0, 'gain without admission')
        if idx == 0:
            require(ask == can * (pred > 0), 'net threshold')
        else:
            require(pred == 0, 'control estimates')
            if idx in (1,2):
                require(ask == (0 if idx == 1 else can), 'hold/open gate')
    for x in a[1:]:
        require(x[0,4] == a[0,0,4] and x[0,6] == a[0,0,6], 'shared fork trial')


def verify_paired(root):
    root = Path(root)
    out = root / 'paired'
    effects = []
    waiting = []
    worlds = ('stable', 'switch')
    counts = ('eligible_lines','opportunities','possible','searched','accepted','successful')
    stats = {w: dict.fromkeys(counts, 0) for w in worlds}
    values = {(w, price): [] for w in worlds for price in range(3)}
    for i in range(3):
        with np.load(out / f'paired{i}.npz', allow_pickle=False) as data:
            require(sorted(data.files) == sorted(f'{s}{j}' for j in range(16)
                                                 for s in ('original','extra')), 'archive keys')
            for j in range(16):
                with np.load(root / 'results' / f'fork_{i}_{j:02}.npz', allow_pickle=False) as raw:
                    require(raw['ids'].tolist() == [2026122902+i, 2026123021+i, j], 'pair identifiers')
                    k, rec = int(raw['k']), raw['records']
                require(8 <= k <= 12 and rec.shape == (2,5,20,22), 'primary shape')
                require(rec[0,:,:k] == rec[1,:,:k], 'common history')
                start = rec[1,0,k-1,6]
                prior = history_ok(rec[1,0,k-2:k])
                waiting.append(prior)
                pair, extra = data[f'original{j}'], data[f'extra{j}']
                require(pair.shape == (2,20-k,10) and extra.shape == (2,2,4,20-k,10), 'paired shape')
                segment(pair, start)
                net, hold = rec[1,:2,k:]
                restored = net[:, [12,7,1,2,3,4,13,6,15,11]].copy()
                restored[:,6] -= net[:,14] + net[:,8]*PRICE
                np.testing.assert_allclose(pair[0], restored, rtol=0, atol=1e-14)
                full = np.mean(hold[:,12] + PRICE * hold[:,7])
                real, closed = (np.mean(x[:,0] + PRICE * x[:,1]) for x in pair)
                effects.append([full-real, full-closed, closed-real])
                for sw, world in enumerate(worlds):
                    controls = extra[:,sw]
                    tally = stats[world]
                    tally['eligible_lines'] += int(start < 12)
                    for trial in controls:
                        segment(trial, start)
                        if not sw:
                            require(trial[...,0] == trial[...,9], 'stable exam')
                        first = trial[0,:4]
                        good = (first[:,2] == 1) & (first[:,6] > 0)
                        opened = first[:,3] == 1
                        flags = [good.any(), prior and good.any(), opened.any(),
                                 first[:,5].any(), prior and (good & opened).any()]
                        for key, flag in zip(counts[1:], flags):
                            tally[key] += int(flag)
                    for price in range(3):
                        losses = controls[...,0] + controls[...,1] * (price * PRICE)
                        means = losses.mean(axis=-1).mean(axis=0)
                        values[world, price].append(means[1:] - means[0])
    total, early, late = np.array(effects).T
    np.testing.assert_allclose(total, early + late, rtol=0, atol=1e-14)
    stats.update(columns=COLUMNS, history=sum(waiting),
                 original=dict(total=ci(total), early=ci(early), late=ci(late)))
    for world in worlds:
        prices = {}
        for price in range(3):
            differences = np.array(values[world, price]).T
            prices[str(price)] = dict(zip(('hold','open','slow'), map(ci, differences)))
        stats[world]['prices'] = prices
    compare(json.loads((out / 'summary.json').read_text()), stats)
    return True
