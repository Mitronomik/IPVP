"""D-routing-05. Calibrated selective overrides of a pre-search value policy."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
FOURTH = Path(os.environ.get("IPVP_ROUTING4", HERE.parent / "D-routing-04-20261229"))
sys.path.insert(0, str(FOURTH))
import route4 as d
from score05 import aggregate, RATES, MARGIN, SERIES, LIVES, BLOCK

v = d.v
CUTS = np.array([.025, .10, .25])
SHRINK = 16


def verify_sources():
    d.verify_sources()
    for line in (HERE / 'sources.sha256').read_text().splitlines():
        sha, name = line.split('  ')
        assert hashlib.sha256((FOURTH / name).read_bytes()).hexdigest() == sha


def calibration(targets, valid, bins):
    """Fit on out-of-fold bin memberships and in-pool noisy outcomes only."""
    events = targets[:, :, 2:] * valid[:, :, None]
    counts = events.sum(0)
    prior = counts / np.maximum(1, valid.sum(0))[:, None]
    sizes = (events * targets[:, :, :2]).sum(0) / np.maximum(1, counts)
    tables = []
    for b in range(len(CUTS) + 1):
        inside = (bins == b) & valid[:, :, None]
        tables.append(((inside * events).sum(0) + SHRINK * prior) /
                      (inside.sum(0) + SHRINK))
    return sizes, np.stack(tables, axis=2)


def calibrate(prob, table, valid):
    bins = np.searchsorted(CUTS, prob, side='right')
    estimates = np.take_along_axis(table, bins[:, :, None], axis=2)[:, :, 0]
    estimates[~valid] = 0.
    return estimates / np.maximum(1., estimates.sum(1, keepdims=True))


def fit(seed, vectors, pools):
    x = np.concatenate(vectors)
    y = np.concatenate(pools['feedback'])
    ids = np.concatenate(pools['ids'])
    bins = np.empty((len(x), 2, 2), dtype=np.int8)
    folds = np.repeat(np.arange(4), 120)
    for k in range(4):
        train = folds != k
        fold = d.Heads(seed)
        fold.train(x[train], y[train], ids[train], np.arange(train.sum()))
        for i in np.flatnonzero(~train):
            p = fold.heads(x[i], ids[i])[:, 2:]
            bins[i] = np.searchsorted(CUTS, p, side='right')
    model = d.Heads(seed)
    perm = (pools['perm'] + 120 * np.arange(4)[:, None]).ravel()
    model.train(x, y, ids, perm)
    sizes, table = calibration(d.labels(y[:, :1] - y[:, 1:]), d.changed(ids), bins)
    model.sizes, model.table = sizes, table
    # The unneeded shuffled training outputs never enter the policies.
    model.weights = model.weights[:, :2].copy()
    model.split = model.split[:, :8].copy()
    return model, bins.reshape(4, 120, 2, 2)


def gains(prob, sizes):
    expected = prob * sizes
    return np.array([0., expected[0, 0] - expected[0, 1],
                     expected[1, 0] - expected[1, 1]])


def challenge(scores, base, sorted_ids):
    distinct = (sorted_ids != sorted_ids[base]).any(1)
    if not distinct.any():
        return base, 0.
    alt = int(np.argmax(np.where(distinct, scores, -np.inf)))
    return alt, scores[alt] - scores[base]


def forecast(model, vector, ids):
    emb = model.embed(vector[None])
    same = ~d.changed(ids)
    old = (emb @ model.weights)[0]
    old[same] = 0.
    p = (emb @ model.split[:, [2, 3, 6, 7]]).reshape(2, 2)
    p = np.clip(p, 0, 1)
    p[same] = 0.
    p /= np.maximum(1., p.sum(1, keepdims=True))
    return np.r_[0., old], p, calibrate(p, model.table, ~same)


def deploy(words, x, y, ranker, model, tariff):
    """Exactly one deployment. Later observations and true keys are unavailable."""
    if x.shape != (48, 4) or y.shape != (48, 2):
        raise ValueError('Only 48 observed pairs are allowed')
    w = v.Window(words, x, y)
    ids, vec = v.suggestions(w, ranker)
    cost = v.prices(words, ids)
    old, _, calibrated = forecast(model, vec, ids)
    base = v.select(old, cost, tariff)
    alt, margin = challenge(gains(calibrated, model.sizes) - tariff * cost / 1e6,
                            base, np.sort(ids, axis=1))
    pick = alt if margin > MARGIN else base
    graph, _, _, actual = w.search(ids[pick].tolist())
    assert actual == cost[pick]
    return pick, graph, actual


def choices(ids, vec, cost, model):
    old, prob, calibrated = forecast(model, vec, ids)
    direct = d.choose_scores(model.heads(vec, ids))
    benefit = gains(calibrated, model.sizes)
    uncal = gains(prob, model.sizes)
    sorted_ids = np.sort(ids, axis=1)
    choices, candidates, margins = [], [], []
    for rate in RATES:
        base = v.select(old, cost, rate)
        original = v.select(direct, cost, rate)
        alt, margin = challenge(benefit - rate * cost / 1e6, base, sorted_ids)
        raw, delta = challenge(uncal - rate * cost / 1e6, base, sorted_ids)
        choices.append([alt if margin > MARGIN else base, base, original,
                        0, 1, 2, cost.argmin(), raw if delta > MARGIN else base,
                        alt if margin > 0 else base])
        candidates.append(alt)
        margins.append(margin)
    return dict(decision=np.int8(choices), candidate=np.int8(candidates),
                margin=np.array(margins), prob=prob, gain=old[1:], direct=direct[1:])


def assess(seed, book, ranker, model):
    rows, recipe = v.world(seed, book, True)
    tasks = []
    for _, truth, x, y, target in rows:
        w = v.Window(book, x[:48].copy(), y[:48].copy())
        ids, vec = v.suggestions(w, ranker)
        cost = v.prices(book, ids)
        plans = choices(ids, vec, cost, model)
        # All choices precede any exam search or access to the clean responses.
        cache = {}
        for menu in ids:
            if tuple(menu) not in cache:
                cache[tuple(menu)] = v.panel(w, menu, truth, x[64:], target)
        details = v.stack([cache[tuple(menu)] for menu in ids])
        assert np.array_equal(cost, details['cost'])
        tasks.append(dict(ids=ids, **plans, **details))
    return dict(**recipe, **v.stack(tasks))


def life(s, i):
    seeds = [s + 1000*i + j for j in (100, 201, 202, 203, 204, 301, 302, 303, 304)]
    books = [v.library(seed) for seed in seeds]
    rows, recipe = v.world(seeds[0], books[0])
    ranker, initial = v.train_joint(seeds[0], books[0], ((x[:64], y) for _, _, x, y, _ in rows))
    vec, log = zip(*(v.train_pool(seeds[j], books[j], ranker) for j in range(1, 5)))
    pool = v.stack(log)
    model, bins = fit(seeds[1], vec, pool)
    exams = v.stack([assess(seeds[j], books[j], ranker, model) for j in range(5, 9)])
    return dict(seeds=seeds, books=np.array(books), joint_weights=ranker.w,
                center=model.center, scale=model.scale, weights=model.weights,
                split=model.split, sizes=model.sizes, table=model.table, bins=bins,
                **initial, **{'joint_'+k: y for k, y in recipe.items()},
                **{'pool_'+k: y for k, y in pool.items()}, **exams)


def restore(z, i):
    ranker = d.Ranker(int(z['seeds'][i, 0]))
    ranker.w = z['joint_weights'][i].copy()
    model = d.Heads(int(z['seeds'][i, 1]))
    for key in ('center', 'scale', 'weights', 'split', 'sizes', 'table'):
        setattr(model, key, z[key][i].copy())
    return ranker, model


def read(folder):
    blocks = []
    for s in SERIES:
        for i in range(0, LIVES, BLOCK):
            with np.load(folder / f'{s}_{i:02d}.npz', allow_pickle=False) as z:
                blocks.append(dict(z))
    return {k: np.concatenate([z[k] for z in blocks]) for k in blocks[0]}


def run(folder, verify):
    if not __debug__:
        raise RuntimeError('Assertions required')
    verify_sources()
    if not verify:
        folder.mkdir(exist_ok=False)
    for s in SERIES:
        for i in range(0, LIVES, BLOCK):
            block = v.stack([life(s, j) for j in range(i, i + BLOCK)])
            path = folder / f'{s}_{i:02d}.npz'
            if verify:
                with np.load(path, allow_pickle=False) as saved:
                    assert set(saved.files) == set(block)
                    for key, x in block.items():
                        np.testing.assert_array_equal(x, saved[key], strict=True, err_msg=key)
            else:
                with path.open('xb') as f:
                    np.savez_compressed(f, **block)
            print(s, i, len(block), 'arrays', flush=True)
    z = read(folder)
    assert len(z['seeds']) == LIVES * len(SERIES)
    summary = aggregate(z)
    path = folder / 'summary.json'
    body = json.dumps(summary, indent=2, allow_nan=False) + '\n'
    if verify:
        assert path.read_text() == body
        print('Exact replay matched all arrays and summary.json')
    else:
        with path.open('x') as out:
            out.write(body)
    print(summary['criteria_timing'], summary['criteria_policy'])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('--verify', action='store_true')
    a = p.parse_args()
    run(a.folder, a.verify)
