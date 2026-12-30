"""IPVP-D 0.11. Index over v0.10 programs and a trainable value estimate."""

from pathlib import Path
import sys
import numpy as np
from itertools import combinations
from dataclasses import dataclass

PREV = Path(__file__).resolve().parents[1] / "D-open-19-20261229"
sys.path.append(str(PREV))
from agent19 import execute, BASE, solve, rng, fit_cost, forward_cost  # noqa: E402

H = 32
D = 15


@dataclass
class Graph:
    keys: tuple
    weights: np.ndarray

    def predict(self, x):
        return (
            np.column_stack(
                [BASE.features(x)] + [execute(x, w, j)[:, 4:] for w, j in self.keys]
            )
            @ self.weights
        )


def correlation(x, y):
    # x: programs by bindings by samples. y: samples by two outputs.
    return np.sqrt(
        np.sum((x @ y) ** 2, axis=-1) / (1.0e-10 + (x * x).sum(-1) * np.sum(y * y))
    )


class Window:
    """Observed data only. No test points, regime labels or subsequent outcomes."""

    def __init__(self, words, x, y, validation=16):
        self.words = list(words)
        self.x = x
        self.y = y
        self.cut = len(x) - validation
        assert self.cut >= 12 and validation >= 4
        self.base = BASE.features(x)
        self.cols = []
        self.lengths = np.array(list(map(len, words)), int)
        self.cache = {}
        for w in words:
            stack = []
            for k, op in enumerate(w):
                key = w[: k + 1]
                if key not in self.cache:
                    v = x.T if not k else self.cache[w[:k]]
                    if op == "S":
                        u = np.sin(np.pi * v)
                    elif op == "C":
                        u = np.cos(np.pi * v)
                    elif op == "Q":
                        u = 2 * v * v - 1
                    elif op == "M":
                        u = v * np.roll(x.T, -1, 0)
                    else:
                        raise ValueError(op)
                    self.cache[key] = u
                stack.append(self.cache[key])
            self.cols.append(np.stack(stack, axis=-1))
        self.features = self.describe()

    def describe(self):
        if not self.words:
            return np.empty((0, D))
        y = self.y
        v = np.stack([m[:, :, -1] for m in self.cols])
        corr = correlation(v, y)
        best = np.argmax(corr, axis=1)
        ix = (np.arange(len(v)), best)
        s = corr[ix]
        h = v[ix]
        n = len(y) // 2
        a = correlation(h[:, :n], y[:n])
        b = correlation(h[:, n:], y[n:])
        centered = correlation(h - h.mean(1, keepdims=True), y - y.mean(0))
        c = correlation(np.stack([m[:, :, -2] for m in self.cols]), y)[ix]
        base = correlation(self.base.T, y)
        return np.column_stack(
            [
                np.ones(len(s)),
                s,
                s * s,
                centered,
                a,
                b,
                np.minimum(a, b),
                abs(a - b),
                c,
                c * s,
                np.sort(corr, axis=1)[:, -2],
                s - corr.mean(1),
                np.minimum(self.lengths / 8, 2),
                np.full(len(s), base.max()),
                h.std(1),
            ]
        )

    def design(self, keys):
        return np.column_stack([self.base] + [self.cols[i][j] for i, j in keys])

    def fit(self, keys):
        return Graph(
            tuple((self.words[i], int(j)) for i, j in keys),
            solve(self.design(keys), self.y),
        )

    def scores(self, choices):
        # Equivalent to individual fits. Zero padding leaves the ridge optimum unchanged.
        n = self.cut
        k = max(4 + sum(len(self.words[i]) for i, _ in keys) for keys in choices)
        z = np.zeros((len(choices), len(self.x), k))
        lengths = []
        for i, keys in enumerate(choices):
            design = self.design(keys)
            z[i, :, : design.shape[1]] = design
            lengths.append(design.shape[1] - 4)
        w = solve(z[:, :n], self.y[:n])
        err = ((z[:, n:] @ w - self.y[n:]) ** 2).mean((1, 2))
        return err + 0.0015 * np.array(lengths), len(choices) * (
            fit_cost(n, k) + forward_cost(len(self.x) - n, k)
        )

    def exhaustive(self):
        if not self.words:
            return []
        scores, _ = self.scores(
            [((i, j),) for i in range(len(self.words)) for j in range(4)]
        )
        return np.argsort(scores.reshape(-1, 4).min(1), kind="stable")[:3].tolist()

    def search(self, ids):
        assert len(set(ids)) == len(ids) <= 3
        singles = [()] + [((i, j),) for i in ids for j in range(4)]
        pairs = [
            ((i, j), (p, q))
            for i, p in combinations(ids, 2)
            for j in range(4)
            for q in range(4)
        ]
        choices = singles + pairs
        val, cost = self.scores(choices)
        winner = choices[int(val.argmin())]
        alone = singles[int(val[: len(singles)].argmin())]
        each = [
            singles[1 + 4 * k + int(val[1 + 4 * k : 5 + 4 * k].argmin())]
            for k in range(len(ids))
        ]
        return self.fit(winner), self.fit(alone), each, cost

    def feedback(self, each, x, y):
        def error(keys):
            return ((self.fit(keys).predict(x) - y) ** 2).mean()

        return error(()) - np.array([error(k) for k in each])


class Ranker:
    def __init__(self, seed):
        self.hidden = rng(seed, 501).normal(0, 0.65, (D, H))
        self.w = np.zeros(H)
        self.p = np.eye(H) * 3

    def project(self, f):
        return np.tanh(f @ self.hidden)

    def scores(self, f):
        return f[:, 1] ** 2 + self.project(f) @ self.w

    def retrieve(self, window):
        return np.argsort(-self.scores(window.features), kind="stable")[:3].tolist()

    def update(self, features, gains):
        for f, gain in zip(features, gains):
            z = self.project(f)
            h = self.p @ z
            k = h / (1 + z @ h)
            self.w += k * (np.clip(gain, -1, 1) - f[1] ** 2 - z @ self.w)
            self.p -= np.outer(k, h)

    def state(self):
        return [v.tolist() for v in (self.hidden, self.w, self.p)]

    @classmethod
    def load(cls, state):
        a = cls(0)
        a.hidden, a.w, a.p = map(np.asarray, state)
        return a
