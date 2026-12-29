"""IPVP-D 0.24. Optional verification of a shared refusal."""

import sys
from pathlib import Path
import numpy as np

PREV = Path(__file__).resolve().parents[1] / "D-open-32-20261229"
sys.path.append(str(PREV))
from agent32 import (  # noqa: E402,F401
    Review,
    N,
    BUDGET,
    UNIT,
    backbone,
    world,
    save,
    source,
    timeline,
    rng,
    describe,
    load,
    bellman,
    sigmoid,
)
from agent31 import PREV as SCHOOL  # noqa: E402,F401

SEEDS = (2810101, 2820101, 2830101)
JOBS = [s + i for s in SEEDS for i in range(10)]
PATHS = ("A", "F", "S", "R", "T", "N", "O", "W")
METHODS = (
    "verify",
    "v23",
    "pooled",
    "blind",
    "random",
    "swap",
    "rule",
    "oracle",
    "copy",
)
D, H = 14, 12


class History:
    """Rows for each context and a pooled row. Only revealed facts enter here."""

    def __init__(self):
        self.err = np.full((3, 2), 0.02)
        self.s = np.zeros((3, 2, 4))
        self.s[:, :, 3] = 1

    def update(self, k, wrong, j, answer_wrong):
        for i in (k, 2):
            u, v = self.err[i]
            self.err[i] = (0.82 * u + 0.18 * wrong, 0.95 * v + 0.05 * wrong)
            self.s[i, :, 3] = np.minimum(self.s[i, :, 3] + 1 / 32, 1)
            if j >= 0:
                a = self.s[i, j]
                a[:3] = 0.6 * a[:3] + 0.4 * np.array(
                    [1.0, wrong != answer_wrong, answer_wrong]
                )
                a[3] = 0.0

    def features(self, k, blind=False):
        x = np.empty((2, D))
        x[:, :2] = self.err[k]
        for j in (0, 1):
            x[j, 2:6] = self.s[k, j]
            x[j, 6:10] = self.s[2, j]
            x[j, 10:] = self.s[2, 1 - j]
        if blind:
            x[:, 2:] = [0.0, 0.0, 0.0, 1.0] * 3
        return x

    def vector(self):
        return np.r_[self.err.ravel(), self.s.ravel()]


def batch(seed):
    # Separate synthetic training set. One randomly selected instrument at most.
    r = rng(seed, 331)
    x = []
    y = []
    for _ in range(64):
        memory = History()
        role = int(r.integers(2))
        bad = -1
        for t in range(160):
            if r.random() < 0.028:
                bad = int(r.integers(-1, 2))
            if r.random() < 0.014:
                role = 1 - role
            k = int(r.integers(2))
            p = 0.02 if bad != k else 0.48
            m = int(r.integers(2))
            truth = m ^ int(r.random() < p)
            observed = truth ^ int(r.random() < 0.004)
            wrong = int(m != observed)
            if r.random() < 0.48:
                j = int(r.integers(2))
                vote = (truth ^ int(r.random() < 0.25)) if j == role else m
                error = int(vote != observed)
                x.append(memory.features(k)[j])
                y.append((wrong, error))
            else:
                j, error = -1, 0
            memory.update(k, wrong, j, error)
    return np.array(x), np.array(y)


def predict(w, x):
    return sigmoid(np.tanh(x @ w[0] + w[1]) @ w[2] + w[3])


def train(seed):
    x, y = batch(seed)
    r = rng(seed, 332)
    w = [r.normal(0, 0.35, (D, H)), np.zeros(H), r.normal(0, 0.2, (H, 2)), np.zeros(2)]
    m = [np.zeros_like(p) for p in w]
    v = [np.zeros_like(p) for p in w]
    curve = []
    for t in range(1, 151):
        a = np.tanh(x @ w[0] + w[1])
        z = a @ w[2] + w[3]
        curve.append((np.logaddexp(0, z) - y * z).mean(0))
        d = (sigmoid(z) - y) / len(x)
        b = (d @ w[2].T) * (1 - a * a)
        for k, g in enumerate((x.T @ b, b.sum(0), a.T @ d, d.sum(0))):
            g = g + 0.00015 * w[k]
            m[k] = 0.9 * m[k] + 0.1 * g
            v[k] = 0.999 * v[k] + 0.001 * g * g
            w[k] -= (
                0.025 * m[k] / (1 - 0.9**t) / (np.sqrt(v[k] / (1 - 0.999**t)) + 1e-8)
            )
    return w, np.array(curve), len(y)


class Verifier:
    def __init__(self, name, base, net):
        if name not in METHODS:
            raise ValueError(name)
        self.name = name
        self.base = base
        self.net = net
        self.memory = History()
        self.pending = None

    def decide(self, k, gap, cost, tie, oracle):
        name = self.name
        m = self.memory
        scores = predict(
            self.net, m.features(2 if name == "pooled" else k, name == "blind")
        )
        if name == "swap":
            scores = scores[::-1]
        p = float(scores[:, 0].mean())
        q = scores[:, 1]
        j = tie if q[0] == q[1] else int(q.argmin())
        if name == "random":
            j = tie
        gain = float(p - min(q))
        if name == "rule":
            p = m.err[k, 0]
            match = m.s[2, :, 1]
            j = tie if match[0] == match[1] else int(match.argmax())
            gain = p - 0.25
        if name == "oracle":
            p, j = oracle
            gain = p - 0.25 if j >= 0 else 0
        if name == "v23":
            gain = 0
        return (int(j) if gain * gap > cost else -1), (p, *q, gain)

    def choose(self, desc, k, gap, check, audit, tie, oracle=None):
        if k not in (0, 1) or tie not in (0, 1):
            raise ValueError("invalid input")
        if self.pending is not None:
            raise RuntimeError("feedback pending")
        event, log = self.base.choose(desc, gap, 1, check, audit, 1)
        ch, ans, left, old, alt, test = event[:6]
        extra = -1
        trace = (0.0, 0.0, 0.0, 0.0)
        eligible = int(not old and not alt and left > 0)
        if eligible and self.name != "v23":
            extra, trace = self.decide(k, gap, log[2], tie, oracle)
            if extra >= 0:
                ans = desc[0] if self.name == "copy" else check(extra)
                if ans not in (0, 1):
                    raise ValueError("invalid vote")
                self.base.base.left -= 1
                left -= 1
        self.pending = k, desc[0], max(ch, extra), ans
        return (ch, int(ans), int(left), old, alt, test, extra, eligible), (
            *log[:4],
            *trace,
        )

    def observe(self, loss):
        if self.pending is None:
            raise RuntimeError("choose first")
        k, m, j, ans = self.pending
        self.base.observe(loss)
        winner = int(loss[1] < loss[0])
        self.memory.update(k, int(m != winner), j, int(ans != winner))
        self.pending = None

    def state(self):
        return np.r_[self.base.state(), self.memory.vector()]
