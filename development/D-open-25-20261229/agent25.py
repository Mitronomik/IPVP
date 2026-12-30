"""IPVP-D 0.16. Learned delayed costs of five memory operations."""

import sys
from pathlib import Path
import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1] / "D-open-24-20261229"))
from agent24 import Agent as Prior, CAP, known, rng  # noqa: E402

ACTIONS = ("keep", "recall", "repair", "probe", "grow")
METHODS = ("long", "short", "shuffle", "wait", "rush", "limited", "v15")
D, H = 18, 32


def initialize(seed):
    r = rng(seed, 251)
    return [
        r.normal(0, 0.27, (D, H)),
        np.zeros(H),
        r.normal(0, 0.15, (H, 5)),
        np.zeros(5),
    ]


def values(w, x):
    return np.tanh(x @ w[0] + w[1]) @ w[2] + w[3]


def fit(seed, x, act, y):
    # All heads share a hidden layer. Only the sampled action receives a target.
    w = initialize(seed)
    mean = float(y.mean())
    w[3][:] = mean
    m = [np.zeros_like(p) for p in w]
    v = [np.zeros_like(p) for p in w]
    rows = np.arange(len(y))
    losses = []
    for epoch in range(1, 101):
        h = np.tanh(x @ w[0] + w[1])
        pred = h @ w[2] + w[3]
        residual = pred[rows, act] - y
        losses.append(np.mean(residual**2))
        d = np.zeros_like(pred)
        d[rows, act] = 2 * residual / len(y)
        back = (d @ w[2].T) * (1 - h * h)
        grad = (x.T @ back, back.sum(0), h.T @ d, d.sum(0))
        for i, g in enumerate(grad):
            m[i] = 0.9 * m[i] + 0.1 * g
            v[i] = 0.999 * v[i] + 0.001 * g * g
            w[i] -= (
                0.008
                * (m[i] / (1 - 0.9**epoch))
                / (np.sqrt(v[i] / (1 - 0.999**epoch)) + 1e-8)
            )
    return w, np.array(losses)


class Agent(Prior):
    def __init__(self, seed, method, weights=None):
        super().__init__(seed, method)
        self.weights = weights
        self.gate = None
        self.can_grow = True
        self.context = None

    def info(self, q):
        # Last eight paid observations in the current routing context.
        m = self.maps[self.active]
        history = self.history
        bad = [k for k, s in history if s < 0]
        if not bad or not history or history[-1][1] > 0:
            return None
        n = int(known(m).sum())
        if n < 3:
            return None
        alt = self.options()
        score, j = alt[0] if alt else (0, -1)
        disputed = max(reversed(bad), key=bad.count)
        ev = self.evidence
        x = np.array(
            [
                len(history) / 8,
                len(bad) / 8,
                len(set(bad)) / 6,
                bad.count(disputed) / 8,
                float(q in bad),
                float(q == disputed),
                n / 6,
                float(self.active == 0),
                len(self.maps) / CAP,
                score / 8,
                (alt[1][0] if len(alt) > 1 else 0) / 8,
                sum(b for _, _, _, _, b in ev) / 8,
                sum(a for _, _, _, a, _ in ev) / 8,
                sum(s < 0 for _, s in history[-3:]) / 3,
                float(m[q].max() >= 0.5),
                float(j >= 0 and self.maps[j][q].max() >= 0.5),
                float(j >= 0 and self.maps[j][q].argmax() != m[q].argmax()),
                float(any(k == disputed and b for k, _, _, _, b in ev)),
            ]
        )
        valid = [0, 3]
        if j >= 0:
            valid.append(1)
        if self.active != 0:
            valid.append(2)
        if self.can_grow and len(self.maps) < CAP:
            valid.append(4)
        return x, valid, disputed, j, score

    def decide(self, context, u):
        x, valid, _, _, score = context
        if self.method == "explore":
            return valid[int(u * len(valid))]
        if self.method in ("long", "short", "shuffle"):
            pred = values(self.weights, x)
            return min(valid, key=lambda k: pred[k])
        if self.method == "rush" and 4 in valid:
            return 4
        if 1 in valid and score >= 2:
            return 1
        if (
            4 in valid
            and x[2] >= 0.5
            and (self.method != "limited" or len(self.maps) == 1)
        ):
            return 4
        if 2 in valid and (x[3] >= 0.25 or (self.method == "limited" and x[2] >= 0.5)):
            return 2
        return 3

    def choose(self, query, coin, u):
        if self.pending is not None:
            raise RuntimeError("feedback pending")
        q = int(query)
        context = self.info(q)
        self.context = context
        action = -1 if context is None else self.decide(context, u)
        if action == 4:
            self.maps.append(np.zeros((6, 6)))
            self.count.append(np.zeros(6, dtype=int))
            self.born.append(self.t)
            self.activate(len(self.maps) - 1)
            self.evidence = []
        elif action == 1:
            self.activate(context[3])
            self.evidence = []
        elif action == 2:
            k = context[2]
            row = self.maps[self.active][k]
            row[:] = 0
            for key, first, second, x, y in self.evidence:
                if key == k:
                    row[[first, second]] += 0.72 * (
                        2 * np.array([x, y]) - 1 - row[[first, second]]
                    )
            if row.max() < 0:
                row[:] = 0
            self.history = [(i, s) for i, s in self.history if i != k]
        row = self.maps[self.active][q]
        first = int(row.argmax())
        choices = [k for k in range(6) if k != first]
        probe = choices[int(coin * 5)]
        if row[first] < 0.5:
            fresh = [k for k in choices if row[k] == 0]
            if fresh:
                probe = fresh[int(coin * len(fresh))]
        if action == 3:
            # Seek an address on which a stored hypothesis disagrees.
            for _, j in self.options():
                candidate = self.maps[j][q]
                if candidate.max() >= 0.5 and candidate.argmax() != first:
                    probe = int(candidate.argmax())
                    break
            else:
                # Cover addresses not recently checked for this query.
                used = {k for i, a, b, _, _ in self.evidence if i == q for k in (a, b)}
                fresh = [k for k in choices if k not in used]
                if fresh:
                    probe = fresh[int(coin * len(fresh))]
        self.pending = q, first, probe
        return first, probe, self.active, action

    def observe(self, observed, base):
        if self.pending is None:
            raise RuntimeError("choose first")
        q, a, b = self.pending
        self.pending = None
        self.t += 1
        x, y = [int(e < 0.010 and e < 0.35 * base) for e in observed]
        self.evidence = (self.evidence + [(q, a, b, x, y)])[-8:]
        row = self.maps[self.active][q]
        if row[a] >= 0.5:
            self.history = (self.history + [(q, 1 if x else -1)])[-8:]
        elif self.active:
            row[[a, b]] += 0.72 * (2 * np.array([x, y]) - 1 - row[[a, b]])
            if row.max() < 0:
                row[:] = 0
