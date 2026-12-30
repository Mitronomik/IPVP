"""IPVP-D 0.22. A learned alternative and two online arbitration logits."""

import sys
from pathlib import Path
import numpy as np

PREV = Path(__file__).resolve().parents[1] / "D-open-30-20261229"
sys.path.append(str(PREV))
from agent30 import (  # noqa: E402,F401
    rng,
    BUDGET,
    PRICES,
    N,
    UNIT,
    load,
    risk,
    sigmoid,
    logit,
    gradient,
    describe,
    backbone,
    bellman,
    timeline,
    save,
    source,
    world,
)

SEEDS = (2610101, 2620101, 2630101)
JOBS = [s + i for s in SEEDS for i in range(10)]
PATHS = ("A", "U", "M", "R", "O", "K", "G")
METHODS = ("repair", "off", "replace", "mismatch", "lag", "paid", "intact", "relearn")
PRIOR = -1.6
EPS = 0.001


def features(p, q, g):
    return np.stack((2 * p - 0.5, 2 * q - 0.5, np.log1p(10 * g) - 1), axis=-1)


def train(seed, net, q, z):
    """Only Open 30 training observations. No malfunction labels."""
    gap = z["tgap"]
    x = features(risk(net, z["tx"]), q[z["tchoice"]], gap)
    i = np.arange(len(x))
    loss = z["tloss"]
    y = np.clip((loss[i, z["tm"]] - loss[i, z["tprobe"]]) / (gap + EPS), -1, 1)
    r = rng(seed, 311)
    w = [r.normal(0, 0.35, (3, 12)), np.zeros(12), r.normal(0, 0.15, 12), np.zeros(1)]
    m = [np.zeros_like(p) for p in w]
    v = [np.zeros_like(p) for p in w]
    hist = []
    for t in range(1, 151):
        h = np.tanh(x @ w[0] + w[1])
        d = h @ w[2] + w[3][0] - y
        hist.append(np.mean(d * d))
        d *= 2 / len(x)
        b = d[:, None] * w[2] * (1 - h * h)
        for k, g in enumerate((x.T @ b, b.sum(0), h.T @ d, d.sum(keepdims=True))):
            g = g + 0.0005 * w[k]
            m[k] = 0.9 * m[k] + 0.1 * g
            v[k] = 0.999 * v[k] + 0.001 * g * g
            w[k] -= 0.02 * m[k] / (1 - 0.9**t) / (np.sqrt(v[k] / (1 - 0.999**t)) + 1e-8)
    return w, np.array(hist)


def standard(p, q, gap, cost):
    return (p - q) * gap > cost


class Policy:
    def __init__(self, name, net, q, w, V):
        if name not in METHODS:
            raise ValueError(name)
        self.name = name
        self.net = [a.copy() for a in net]
        self.q = logit(q)
        self.w = w
        self.V = V
        self.gate = np.full(2, PRIOR)
        self.last = 0.0
        self.left = BUDGET
        self.t = 0
        self.pending = None

    def choose(self, desc, gap, price, check, propose=standard):
        if self.pending is not None or self.t >= N:
            raise RuntimeError("feedback pending or horizon reached")
        if price not in PRICES or gap < 0 or not np.isfinite(gap):
            raise ValueError("invalid offer")
        major, x, _ = desc
        q = sigmoid(self.q)
        j = int(q.argmin())
        p = float(risk(self.net, x))
        row = self.V[N - self.t - 1]
        feasible = self.left >= price
        cost = UNIT * price + (
            row[self.left] - row[self.left - price] if feasible else 0.0
        )
        # The stand supplies a single bit through the replaceable proposal function.
        original = int(feasible and propose(p, q[j], gap, cost))
        a, b, c, d = self.w
        value = float(
            (np.tanh(features(p, q[j], gap) @ a + b) @ c + d[0]) * (gap + EPS)
        )
        alt = int(feasible and value > cost)
        use = self.name == "replace" or (
            self.name in ("repair", "mismatch", "lag", "paid")
            and self.gate[original] > 0
        )
        buy = alt if use else original
        if self.name == "intact":
            buy = int(feasible and standard(p, q[j], gap, cost))
        answer = major
        if buy:
            answer = check(j)
            if answer not in (0, 1):
                raise ValueError("invalid reply")
            self.left -= price
        channel = j if buy else -1
        self.pending = major, x, channel, answer, original, alt, cost, gap, q[j]
        return (channel, int(answer), self.left, original, alt), (
            p,
            q[j],
            cost,
            value,
            *self.gate,
        )

    def observe(self, loss):
        if self.pending is None:
            raise RuntimeError("choose first")
        if np.shape(loss) != (2,) or not np.isfinite(loss).all():
            raise ValueError("expected two losses")
        m, x, j, ans, old, new, cost, gap, q = self.pending
        # The paid loss is never looked up when no answer has been bought.
        ref = loss[ans] if j >= 0 else min(loss) + q * gap
        benefit = (loss[m] - ref) / (gap + EPS)
        signal = self.last if self.name == "lag" else benefit
        advantage = (new - old) * float(np.clip(signal - cost / (gap + EPS), -1, 1))
        if self.name == "mismatch":
            advantage = float(new != old)
        if self.name == "paid" and j < 0:
            advantage = 0.0
        if self.name in ("repair", "mismatch", "lag", "paid"):
            # Gradient ascent on |advantage|-weighted binary log likelihood.
            delta = 0.0
            if advantage:
                delta = (
                    3.2
                    * abs(advantage)
                    * (float(advantage > 0) - float(sigmoid(self.gate[old])))
                )
            self.gate[:] = PRIOR + 0.96 * (self.gate - PRIOR)
            self.gate[old] += delta
        if self.name == "relearn":
            y = int(loss[1] < loss[0])
            gradient(self.net, x, float(m != y))
            if j >= 0:
                self.q[j] += 1.6 * (float(ans != y) - q)
        self.pending = None
        self.t += 1
        self.last = benefit
        return float(benefit), advantage
