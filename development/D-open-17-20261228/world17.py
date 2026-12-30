"""Private simulator. No labels or noiseless outputs in the agent interface."""

import numpy as np
from agent17 import PREV, BASE, rng, waves, interaction
from world16 import unit, policy

SEEDS = (1210001, 1220001, 1230001)
MODES = ("mixed", "drift", "stable", "noise")
KINDS = ("source", "return", "mix", "local", "novel", "product")


def network(seed):
    if seed not in SEEDS:
        raise ValueError(seed)
    with np.load(PREV / "raw" / f"train{seed-100000}.npz") as f:
        return policy(f)


class Stream:
    def __init__(self, seed, mode):
        if mode not in MODES:
            raise ValueError(mode)
        self.seed = seed
        r = rng(seed, 213)
        self.base = r.normal(0, 0.28, (4, 2))
        w = np.stack([unit(r, (2, 2)) for _ in range(16)])
        a, b = [r.permutation(8) * 2 + j for j in (0, 1)]
        pairs = [(int(u), int(v)) for u, v in zip(a[:4], b[:4])]
        self.laws = [(0, p, w[list(p)], None) for p in pairs]
        # All causal compositions are generated independently of the policies.
        returns = list(map(int, r.permutation(4)))
        if returns[0] == 3:
            returns[0], returns[1] = returns[1], returns[0]
        used = set(map(frozenset, pairs))
        for block in range(4):
            for kind in r.permutation(np.arange(1, 6)):
                edge = None
                if kind == 1:
                    keys = pairs[returns[block]]
                    coeff = w[list(keys)]
                elif kind == 3:
                    keys = pairs[block]
                    coeff = w[list(keys)]
                    coeff[block % 2] = -coeff[block % 2]
                elif kind == 4:
                    keys = (int(a[4 + block]), int(b[4 + block]))
                    coeff = np.stack([unit(r, (2, 2)) for _ in keys])
                else:
                    while True:
                        i, j, k = r.permutation(4)[:3]
                        keys = (int(a[i]), int(b[j]))
                        if kind == 2:
                            keys += (pairs[k][int(r.integers(2))],)
                        if frozenset(keys) not in used:
                            break
                    used.add(frozenset(keys))
                    coeff = w[list(keys)]
                    if kind == 5:
                        edge = 0.95 * unit(r, (4, 2))
                self.laws.append((int(kind), keys, coeff, edge))
        lengths = r.integers(80, 113, len(self.laws))
        if mode in ("stable", "noise"):
            self.laws = self.laws[:1]
            lengths = [512]
        self.cuts = np.r_[0, np.cumsum(lengths)]
        self.kinds = np.array([v[0] for v in self.laws], int)
        self.x = r.uniform(-1, 1, (self.cuts[-1], 4))
        targets = []
        for j, (start, end) in enumerate(zip(self.cuts, self.cuts[1:])):
            u = self.x[start:end]
            y = self.mean(j, u)
            if mode == "drift" and j:
                alpha = np.arange(1, 41)[:, None] / 40
                y[:40] = alpha * y[:40] + (1 - alpha) * self.mean(j - 1, u[:40])
            targets.append(y)
        self.target = np.vstack(targets)
        self.y = self.target + r.normal(
            0, 0.25 if mode == "noise" else 0.06, self.target.shape
        )

    def mean(self, j, x):
        _, keys, w, edge = self.laws[j]
        z = waves(x, keys)
        y = BASE.features(x) @ self.base + z @ w.reshape(-1, 2)
        if edge is not None:
            y += interaction(z.reshape(len(x), -1, 2), (0, 1)) @ edge
        return y
