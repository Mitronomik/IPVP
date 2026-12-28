"""Private simulator and controller training distributions. No imports by agent16."""

import numpy as np
from agent16 import rng, waves, BASE, solve, loss, mlp, evidence, KEYS

SEEDS = (1110001, 1120001, 1130001)
MODES = ("mix", "link", "drift", "fresh", "stable", "noise")


def unit(r, shape):
    w = r.normal(size=shape)
    return w / np.linalg.norm(w)


def policy(f):
    return {k: f[k] for k in KEYS}


def train(seed):
    rows = []
    for s in range(seed + 1, seed + 3073):
        r = rng(s, 191)
        n = int(r.choice([12, 18, 24, 30, 36, 48, 72, 96, 128]))
        count = int(r.integers(1, min(6, n // 5) + 1))
        keys = r.permutation(16)[:count]
        x = r.uniform(-1, 1, (n + 64, 4))
        h = np.column_stack([BASE.features(x), waves(x, keys)])
        w = np.vstack([r.normal(0, 0.35, (4, 2)), *[unit(r, (2, 2)) for _ in keys]])
        sigma = r.choice([0.06, 0.06, 0.12, 0.25])
        y = h @ w + r.normal(0, sigma, (len(x), 2))
        c = solve(h[:n], y[:n])
        old = w[4:6].copy()
        mode = int(r.integers(6))
        if mode == 3:
            old = -old
        if mode == 4:
            old = unit(r, (2, 2))
        if mode == 5:
            old += r.normal(0, 0.12, (2, 2))
        old += r.normal(0, r.choice([0.006, 0.012, 0.026, 0.07]), (2, 2))
        z = h[:n, 4:6]
        f = evidence(z, y[:n] - h[:n] @ c + z @ c[4:6], old, c[4:6])
        costs = [loss(h[n:] @ c, y[n:])]
        c[4:6] = old
        costs.append(loss(h[n:] @ c, y[n:]))
        rows.append((f, costs))
    f, cost = map(np.stack, zip(*rows))
    mu = f.mean(0)
    sd = np.maximum(0.01, f.std(0))
    labels = cost.argmin(1)
    net = mlp((f - mu) / sd, np.eye(2)[labels], rng(seed, 192), True)
    return dict(features=f, cost=cost, mu=mu, sd=sd, labels=labels, **net)


class World:
    def __init__(self, seed, mode):
        self.seed = seed
        self.mode = mode
        r = rng(seed, 193)
        self.pairs = np.column_stack(
            [r.permutation(8)[:4] * 2, r.permutation(8)[:4] * 2 + 1]
        )
        self.base = r.normal(0, 0.28, (4, 2))
        self.w = np.stack([unit(r, (2, 2)) for _ in range(16)])
        self.link = np.stack([0.75 * unit(r, (4, 2)) for _ in range(6)])
        self.sets = list(map(tuple, self.pairs.tolist()))
        while len(self.sets) < 10:
            i, j, k = r.permutation(4)[:3]
            a, b, c = (
                int(self.pairs[i, 0]),
                int(self.pairs[j, 1]),
                int(self.pairs[k, r.integers(2)]),
            )
            if {a, b, c} not in [set(v) for v in self.sets]:
                self.sets.append((a, b, c))
        self.sets += [self.sets[j] for j in r.permutation(4)[:2]]
        lengths = r.integers(96, 129, len(self.sets))
        if mode in ("stable", "noise"):
            self.sets = self.sets[:1]
            lengths = [512]
        self.cuts = np.r_[0, np.cumsum(lengths)]
        n = self.cuts[-1]
        self.x = r.uniform(-1, 1, (n, 4))
        self.target = np.vstack(
            [
                self.mean(j, self.x[a:b], True)
                for j, (a, b) in enumerate(zip(self.cuts, self.cuts[1:]))
            ]
        )
        self.y = self.target + r.normal(0, 0.25 if mode == "noise" else 0.06, (n, 2))

    def weight(self, j, k):
        flip = 4 <= j < 10 and (self.mode == "fresh" or k == self.sets[j][2])
        return -self.w[k] if flip else self.w[k]

    def mean(self, j, x, transition=False):
        keys = self.sets[j]
        z = waves(x, keys).reshape(len(x), -1, 2)
        out = BASE.features(x) @ self.base
        for i, k in enumerate(keys):
            out += z[:, i] @ self.weight(j, k)
        if self.mode == "link" and 4 <= j < 10:
            out += (z[:, 0, :, None] * z[:, 1, None, :]).reshape(len(x), 4) @ self.link[
                j - 4
            ]
        if self.mode == "drift" and j and transition:
            a = np.minimum(1, np.arange(1, len(x) + 1)[:, None] / 48)
            out = a * out + (1 - a) * self.mean(j - 1, x)
        return out
