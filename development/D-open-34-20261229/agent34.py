"""IPVP-D 0.25: predict the value of improving one's own sample."""

import sys
from pathlib import Path
import numpy as np

PREV = Path(__file__).resolve().parents[1] / "D-open-33-20261229"
sys.path.append(str(PREV))
from agent33 import (  # noqa: E402,F401
    Verifier,
    Review,
    History,
    predict,
    sigmoid,
    N,
    UNIT,
    BUDGET,
    load,
    describe,
    rng,
    backbone,
    world,
    save,
    source,
    timeline,
)

SEEDS = (2910101, 2920101, 2930101)
JOBS = [s + i for s in SEEDS for i in range(10)]
METHODS = (
    "search",
    "v24",
    "myopic",
    "blind",
    "swap",
    "alternate",
    "random",
    "window",
    "oracle",
)
PATHS = ("A", "F", "S", "R", "T", "N", "O", "L", "X", "H")
SIZE = 12
EYE = np.eye(4)


class Sample:
    def __init__(self):
        self.rows = [[], []]
        self.age = [48, 48]
        self.last = -1

    def add(self, j, wrong, err):
        self.age = [min(i + 1, 48) for i in self.age]
        if j >= 0:
            self.rows[j] = (self.rows[j] + [2 * int(wrong) + int(err)])[-SIZE:]
            self.age[j] = 0
            self.last = j

    def vector(self):
        return np.array(
            [*self.age, self.last]
            + [i for row in self.rows for i in [-1] * (SIZE - len(row)) + row]
        )

    def feat(self):
        a = np.zeros((2, 6))
        for j, row in enumerate(self.rows):
            n = len(row)
            a[j, :2] = n / SIZE, self.age[j] / 48
            if n:
                a[j, 2:] = np.bincount(row, minlength=4) / n
        return a


def inputs(risk, h):
    return np.concatenate([risk, h[0], h[1]])


def batch(seed):
    r = rng(seed, 341)
    x = []
    y = []
    for _ in range(64):
        sample = Sample()
        err = np.full((2, 2), 0.02)
        role = int(r.integers(-1, 2))
        bad = -1
        bias = r.choice([0.05, 0.5, 0.95])
        for t in range(160):
            if r.random() < 0.028:
                bad = int(r.integers(-1, 2))
            if r.random() < 0.018:
                role = int(r.integers(-1, 2))
            if r.random() < 0.04:
                bias = r.choice([0.05, 0.5, 0.95])
            k = int(r.integers(2))
            truth = int(r.integers(2))
            major = truth ^ int(r.random() < (0.48 if bad == k else 0.02))
            obs = truth ^ int(r.random() < 0.004)
            wrong = int(major != obs)
            j = -1
            fail = 0
            if r.random() < 0.48:
                j = int(r.random() < bias)
                reply = truth ^ int(r.random() < 0.25) if j == role else major
                fail = int(reply != obs)
                x.append(inputs(err[k], sample.feat()[:: 1 - 2 * j]))
                y.append((wrong, fail))
            sample.add(j, wrong, fail)
            err[k] = err[k] * [0.82, 0.95] + np.array([0.18, 0.05]) * wrong
    return np.asarray(x), np.asarray(y)


def train(seed):
    x, y = batch(seed)
    r = rng(seed, 342)
    w = [
        r.normal(0, 0.35, (14, 12)),
        np.zeros(12),
        r.normal(0, 0.2, (12, 2)),
        np.zeros(2),
    ]
    mask = EYE[:2, :2][y[:, 0]]
    m = [np.zeros_like(p) for p in w]
    v = [np.zeros_like(p) for p in w]
    curve = []
    for t in range(1, 151):
        a = np.tanh(x @ w[0] + w[1])
        z = a @ w[2] + w[3]
        curve.append(
            ((np.logaddexp(0, z) - y[:, 1, None] * z) * mask).sum(0) / mask.sum(0)
        )
        d = (sigmoid(z) - y[:, 1, None]) * mask / mask.sum(0)
        b = (d @ w[2].T) * (1 - a * a)
        for k, g in enumerate((x.T @ b, b.sum(0), a.T @ d, d.sum(0))):
            g = g + 0.00015 * w[k]
            m[k] = 0.9 * m[k] + 0.1 * g
            v[k] = 0.999 * v[k] + 0.001 * g * g
            w[k] -= (
                0.025 * m[k] / (1 - 0.9**t) / (np.sqrt(v[k] / (1 - 0.999**t)) + 1e-8)
            )
    return w, np.array(curve), len(y)


def values(w, sample, risk, mode, gap, cost):
    # Eleven possible states: now, two skips and eight paid outcomes.
    h = sample.feat()
    features = np.broadcast_to(h, (11, 2, 6)).copy()
    features[1:, :, 1] = np.minimum(1, h[:, 1] + 1 / 48)
    rates = np.empty((11, 2))
    rates[0] = risk
    future = risk * np.array([0.82, 0.95]) + np.array([[0, 0], [0.18, 0.05]])
    rates[1:3] = future
    for j in (0, 1):
        block = slice(3 + 4 * j, 7 + 4 * j)
        rates[block] = future[[0, 0, 1, 1]]
        row = sample.rows[j]
        n = len(row)
        counts = h[j, 2:] * n
        if n == SIZE:
            counts -= EYE[row[0]]
        size = min(SIZE, n + 1)
        features[block, j, 0] = size / SIZE
        features[block, j, 1] = 0.0
        features[block, j, 2:] = (counts + EYE) / size
    if mode == "blind":
        features[:, :, :2] = 0.0
    if mode == "swap":
        features[:, :, :2] = features[:, ::-1, :2].copy()
    data = np.empty((11, 2, 14))
    data[:, :, :2] = rates[:, None, :]
    data[:, :, 2:8] = features
    data[:, :, 8:] = features[:, ::-1]
    conditional = predict(w, data)
    p = rates[:, 0]
    err = (1 - p[:, None]) * conditional[:, :, 0] + p[:, None] * conditional[:, :, 1]
    instant = (p[:, None] - err) * gap - cost
    future_value = np.maximum(0.0, instant.max(1))
    prob = (
        np.stack([1 - conditional[0], conditional[0]], axis=-1)
        * np.array([1 - p[0], p[0]])[None, :, None]
    )
    delta = future_value[3:].reshape(2, 2, 2) - future_value[1:3][None, :, None]
    info = np.maximum(0, (prob * delta).sum((1, 2)))
    score = instant[0] + (0 if mode == "myopic" else 3) * info
    return score, instant[0], info, err[0]


def pick(score, tie):
    if max(score) <= 0:
        return -1
    return tie if score[0] == score[1] else int(score.argmax())


class Explorer(Verifier):
    def __init__(self, mode, base, net, w):
        if mode not in METHODS:
            raise ValueError(mode)
        super().__init__("verify", base, net)
        self.mode = mode
        self.w = w
        self.sample = Sample()
        self.prev = -1
        self.detail = np.zeros(6)

    def choose(self, *args, **kwargs):
        self.detail = np.zeros(6)
        return super().choose(*args, **kwargs)

    def decide(self, k, gap, cost, tie, oracle):
        mode = self.mode
        if mode == "v24":
            return super().decide(k, gap, cost, tie, None)
        risk = self.memory.err[k]
        p = risk[0]
        if mode == "window":
            rates = [
                sum(v in (1, 2) for v in row) / max(1, len(row))
                for row in self.sample.rows
            ]
            j = tie if rates[0] == rates[1] else int(rates[1] > rates[0])
            return (j if (p - 0.25) * gap > cost else -1), (p, *rates, p - 0.25)
        if mode == "oracle":
            p, j, q = oracle
            return (j if j >= 0 and (p - q) * gap > cost else -1), (p, q, q, p - q)
        score, now, info, q = values(self.w, self.sample, risk, mode, gap, cost)
        j = pick(score, tie)
        if j >= 0:
            if mode == "random":
                j = tie
            if mode == "alternate":
                j = 1 - self.prev if self.prev >= 0 else tie
        self.detail = np.r_[now, info, score]
        return j, (p, *q, float(max(score)))

    def observe(self, loss, hide=False):
        if self.pending is None:
            raise RuntimeError("choose first")
        k, m, j, ans = self.pending
        if self.base.pending[0] < 0 and j >= 0:
            self.prev = j
        if hide:
            if j < 0 or self.base.pending[0] >= 0:
                raise ValueError("can hide only an extra answer")
            self.pending = k, m, -1, m
            j = -1
        super().observe(loss)
        obs = int(loss[1] < loss[0])
        self.sample.add(j, m != obs, ans != obs)

    def state(self):
        return np.r_[super().state(), self.sample.vector(), self.prev]
