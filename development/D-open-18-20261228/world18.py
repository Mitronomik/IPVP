"""Private evaluation streams. Six change types without agent-visible boundaries."""

import numpy as np
from agent18 import rng
from world17 import Stream, network as historical
from world16 import unit

SEEDS = (1310001, 1320001, 1330001)
MODES = ("mixed", "drift", "stable", "noise")
KINDS = ("source", "return", "mix", "local", "novel", "product", "swap")


def network(seed):
    if seed not in SEEDS:
        raise ValueError(seed)
    return historical(seed - 100000)


class World(Stream):
    def __init__(self, seed, mode):
        if mode not in MODES:
            raise ValueError(mode)
        self.seed = seed
        r = rng(seed, 314)
        self.base = r.normal(0, 0.28, (4, 2))
        w = np.stack([unit(r, (2, 2)) for _ in range(16)])
        a, b = [r.permutation(8) * 2 + j for j in (0, 1)]
        pairs = [(int(u), int(v)) for u, v in zip(a[:4], b[:4])]
        self.laws = [(0, p, w[list(p)], None) for p in pairs]
        used = set(map(frozenset, pairs))
        for block in range(5):
            for kind in r.permutation(np.arange(1, 7)):
                edge = None
                if kind == 1:
                    keys = pairs[block % 4]
                    coeff = w[list(keys)]
                elif kind == 3:
                    keys = pairs[(block + 1) % 4]
                    coeff = w[list(keys)]
                    j = block % 2
                    if block < 3:
                        coeff[j] *= -1
                    else:
                        coeff[j] = coeff[j] @ np.array([[0.0, -1.0], [1.0, 0.0]])
                elif kind == 4:
                    keys = (int(a[4 + block % 4]), int(b[4 + (block + block // 4) % 4]))
                    coeff = np.stack([unit(r, (2, 2)) for _ in keys])
                else:
                    while True:
                        i, j, k = r.permutation(4)[:3]
                        keys = (int(a[i]), int(b[j]))
                        if kind == 2:
                            keys += (pairs[k][int(r.integers(2))],)
                        if kind == 6:
                            keys = (
                                (int(a[i]), int(b[4 + k]))
                                if block % 2
                                else (int(a[4 + k]), int(b[i]))
                            )
                        if frozenset(keys) not in used:
                            break
                    used.add(frozenset(keys))
                    coeff = w[list(keys)]
                    if kind == 5:
                        edge = 0.95 * unit(r, (4, 2))
                    if kind == 6:
                        coeff[block % 2] = unit(r, (2, 2))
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
