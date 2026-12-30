"""Private simulator. No program, boundary, phase or exact answer enters the controller."""

import numpy as np
from agent19 import rng
from world18 import network as previous
from world16 import unit

SEEDS = (1410001, 1420001, 1430001)
MODES = ("mixed", "stable", "noise")


def network(seed):
    return previous(seed - 100000)


def laws(seed):
    r = rng(seed, 412)
    words = []
    for length in (2, 2, 3, 3):
        while True:
            w = "".join("SCQM"[i] for i in r.integers(4, size=length))
            if w not in words:
                words.append(w)
                break
    return words


def mean(x, w, axis, base, coeff):
    v = x[:, axis]
    y = np.tanh(0.3 * x) @ base
    for op, c in zip(w, coeff):
        if op == "S":
            v = np.sin(np.pi * v)
        elif op == "C":
            v = np.cos(np.pi * v)
        elif op == "Q":
            v = 2 * v**2 - 1
        elif op == "M":
            v = v * x[:, (axis + 1) % 4]
        y += v[:, None] * c
    return y


class World:
    def __init__(self, seed, mode="mixed", source=None):
        self.seed = seed
        self.words = laws(seed if source is None else source)
        r = rng(seed, 413)
        prev = np.full(4, -1)
        self.rules = []
        for _ in range(5):
            for idx in r.permutation(4):
                axis = int(r.choice([i for i in range(4) if i != prev[idx]]))
                prev[idx] = axis
                w = self.words[idx]
                mat = np.stack(
                    [
                        unit(r, 2) * (0.45 if j < len(w) - 1 else 1.0)
                        for j in range(len(w))
                    ]
                )
                self.rules.append((w, axis, r.normal(0, 0.27, (4, 2)), mat))
        lengths = r.integers(80, 113, 20)
        if mode in ("stable", "noise"):
            self.rules = self.rules[:1]
            lengths = [512]
        self.cuts = np.r_[0, np.cumsum(lengths)]
        self.x = r.uniform(-1, 1, (self.cuts[-1], 4))
        self.target = np.vstack(
            [
                mean(self.x[s:t], *law)
                for s, t, law in zip(self.cuts, self.cuts[1:], self.rules)
            ]
        )
        self.y = self.target + r.normal(
            0, 0.25 if mode == "noise" else 0.06, self.target.shape
        )
