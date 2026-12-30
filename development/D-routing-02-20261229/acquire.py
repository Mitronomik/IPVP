"""D-routing-02. Selection can see current noisy windows, never later responses."""
import os
import sys
from pathlib import Path
from itertools import combinations

import numpy as np

DEV = Path(os.environ.get('IPVP_DEVELOPMENT', Path(__file__).resolve().parents[1]))
FIRST = Path(os.environ.get('IPVP_ROUTING', DEV / 'D-routing-01-20261229'))
sys.path.insert(0, str(FIRST))
from routing import Window, Ranker, Switch, suggestions, rng  # noqa: E402

TOL = 1e-10
QUOTA = 30


def inspect_window(words, ranker, x, y):
    if x.shape != (48, 4) or y.shape != (48, 2):
        raise ValueError('Only the first 48 command-response pairs are allowed')
    w = Window(words, x, y)
    menus, vec = suggestions(w, ranker)
    # Exact reuse only when item order agrees; log both distinct and nominal cost.
    cache = {}
    graphs, costs = [], []
    for ids in menus:
        key = tuple(ids)
        if key not in cache:
            g, _, _, cost = w.search(ids.tolist())
            cache[key] = (g, cost)
        g, cost = cache[key]
        graphs.append(g)
        costs.append(cost)
    pred = [g.predict(x) for g in graphs]
    delta = max(np.mean((a-b)**2) for a,b in combinations(pred, 2))
    return graphs, vec, dict(delta=delta, ids=menus, costs=np.int32(costs),
                             distinct=np.int8(len(cache)),
                             actual=np.int32(sum(c for _, c in cache.values())))


def select(deltas, seed):
    if len(deltas) != 120 or not np.isfinite(deltas).all():
        raise ValueError('Each pool must have 120 finite discrepancies.')
    order = rng(seed, 811).permutation(len(deltas))
    keys = np.where(deltas > TOL, deltas, 0)
    active = order[np.argsort(-keys[order], kind='stable')[:QUOTA]]
    # Match the leading active quota to exactly the same random tie-break order.
    return np.stack((np.sort(active), np.sort(order[:QUOTA]))).astype(np.int16)


def query(graphs, observations):
    x, y = observations
    if x.shape != (16, 4) or y.shape != (16, 2):
        raise ValueError('A query costs exactly 16 pairs')
    return np.array([np.mean((g.predict(x)-y)**2) for g in graphs])


def restore(z, i, policy=0):
    ranker = Ranker(int(z['seeds'][i, 0]))
    ranker.w = z['joint_weights'][i].copy()
    gate = Switch(int(z['seeds'][i, 1]))
    for key in ('center','scale','weights'):
        setattr(gate, key, z[key][i,policy].copy())
    return ranker, gate
