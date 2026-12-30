"""Private simulator. Exogenous commands allow matched counterfactual evaluation."""

import numpy as np
from agent21 import rng
from world19 import mean, unit
from agent19 import draw_word

SEEDS = (1610001, 1620001, 1630001)
KINDS = ("pair", "single", "absent", "linear", "noise")


class World:
    def __init__(self, seed, words, train=False):
        self.seed = seed
        r = rng(seed, 603)
        blocks = 6 if train else 4
        self.kind = np.concatenate(
            [r.permutation([0, 0, 1, 2, 3, 4]) for _ in range(blocks)]
        )
        self.cuts = np.r_[0, np.cumsum(r.integers(84, 129, len(self.kind)))]
        fault = rng(seed, 604)
        self.bad = fault.permutation(np.arange(len(self.kind)) % 2).astype(bool)
        self.index = np.stack([fault.permutation(len(words)) for _ in self.kind])
        self.x = r.uniform(-1, 1, (self.cuts[-1], 4))
        self.target = np.empty((len(self.x), 2))
        self.y = np.empty_like(self.target)
        for j, k in enumerate(self.kind):
            sub = slice(*self.cuts[j : j + 2])
            x = self.x[sub]
            if k <= 1:
                seq = r.choice(words, 2 - int(k), replace=False)
            elif k == 2:
                w = draw_word(r, 3)
                while w in words:
                    w = draw_word(r, 3)
                seq = [w]
            else:
                seq = []
            target = (
                np.tanh(0.3 * x) @ r.normal(0, 0.45, (4, 2))
                if k != 4
                else np.zeros((len(x), 2))
            )
            for w in seq:
                axis = int(r.integers(4))
                mat = np.stack(
                    [
                        unit(r, 2) * (0.2 if t < len(w) - 1 else 1.0)
                        for t in range(len(w))
                    ]
                )
                target += mean(x, w, axis, np.zeros((4, 2)), mat)
            self.target[sub] = target
            self.y[sub] = target + r.normal(
                0, 0.45 if k == 4 else (0.25 if k == 3 else 0.06), target.shape
            )

    def windows(self):
        start = 60
        while start < len(self.x):
            end = min(
                len(self.x), start + int(rng(self.seed, 602, start).integers(10, 17))
            )
            j = int(np.searchsorted(self.cuts, start, side="right") - 1)
            yield start, end, j
            start = end
