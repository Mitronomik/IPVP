"""Generators isolated from Stream. Labels and exams never cross its API."""

import numpy as np
from agent15 import proposals, fit, predict, loss, rng, mlp, KEYS

SEEDS = (1010001, 1020001, 1030001)
MODES = ("open", "stable", "noise", "shift")
ORDERS = (1, 2, 1, 3, 4, 2, 6, 3, 8, 1, 4, 8)


def law(seed, d, x, shift=False, span=16):
    if d < 1:
        raise ValueError("positive finite order required")
    keys = rng(seed, 171).permutation(max(span, d))[:d]
    r = rng(seed, 172, d)
    freq = 1 + keys // 2 + (0.37 if shift else 0.0)
    theta = np.pi * x[:, keys % 2] * freq + r.uniform(-np.pi, np.pi, d)
    coeff = r.normal(size=(d, 2))
    coeff /= np.linalg.norm(coeff, axis=1, keepdims=True)
    return np.tanh(0.3 * x) @ r.normal(0, 0.5, (4, 2)) + np.sin(
        theta
    ) @ coeff / np.sqrt(d)


def segment(seed, mode, orders=None):
    if orders is None:
        orders = ORDERS if mode == "open" else ((2, 4, 2) if mode == "shift" else (2,))
    r = rng(seed, 173)
    lengths = r.integers(144, 193, size=len(orders)) if len(orders) > 1 else [512]
    x = r.uniform(-1, 1, (sum(lengths), 4))
    cuts = np.r_[0, np.cumsum(lengths)]
    target = np.vstack(
        [
            law(seed, d, x[a:b], mode == "shift", max(16, max(orders)))
            for d, a, b in zip(orders, cuts, cuts[1:])
        ]
    )
    obs = target + r.normal(0, 0.25 if mode == "noise" else 0.06, target.shape)
    return x, obs, target, cuts, np.array(orders)


def train(seed):
    rows = []
    for s in range(seed + 1, seed + 1537):
        r = rng(s, 174)
        order = int(r.integers(1, 10))
        n = int(r.choice([24, 30, 36, 48, 64, 96, 128]))
        limit = max(16, 2 * ((n + 3) // 4))
        wanted = rng(s, 171).permutation(16)[:order]
        keys = list(map(int, r.permutation(wanted)[: int(r.integers(order + 1))]))
        extras = [k for k in range(limit) if k not in wanted]
        keys += list(map(int, r.permutation(extras)[: int(r.integers(4))]))
        x = r.uniform(-1, 1, (n + 64, 4))
        y = law(s, order, x) + r.normal(
            0, r.choice([0.06, 0.06, 0.06, 0.25]), (n + 64, 2)
        )
        opts, f, _ = proposals(x[:n], y[:n], tuple(keys), limit)
        cost = np.full(3, np.inf)
        for j, k in enumerate(opts):
            c = fit(x[:n], y[:n], k)
            cost[j] = loss(predict(x[n:], k, c), y[n:]) + 0.002 * len(k)
        rows.append((f, cost))
    x, cost = map(np.stack, zip(*rows))
    mu = x.mean(0)
    sd = np.maximum(0.01, x.std(0))
    labels = cost.argmin(1)
    net = mlp((x - mu) / sd, np.eye(3)[labels], rng(seed, 175), True)
    return dict(mu=mu, sd=sd, features=x, cost=cost, labels=labels, **net)


def policy(net):
    return {k: net[k] for k in KEYS}
