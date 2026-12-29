"""IPVP-D v0.21. Revisable reliability estimates over two candidate origins."""

import sys
from pathlib import Path
import numpy as np

PREV = Path(__file__).resolve().parents[1] / "D-open-29-20261229"
sys.path.append(str(PREV))
from agent29 import (  # noqa: E402,F401
    N,
    BUDGET,
    UNIT,
    PRICES,
    rng,
    bellman,
    base,
    world,
    save,
    Controller,
    load,
)
from memory29 import rebuild  # noqa: E402
from trials29 import source, timeline  # noqa: E402,F401

SEEDS = (2510101, 2520101, 2530101)
JOBS = [s + i for s in SEEDS for i in range(10)]
PATHS = ("A", "D", "S", "B", "R", "O")
METHODS = (
    "online",
    "fixed",
    "lock_rule",
    "lock_source",
    "blind",
    "shuffle",
    "myopic",
    "pace",
    "tie",
    "v20",
    "analytic",
)
D, H = 8, 12


def backbone(seed):
    a, old, good = base(seed - 100000)
    a.seed = seed
    return a, old, good


def legacy(seed):
    with np.load(
        PREV / "raw" / f"life{seed-100000}.npz", allow_pickle=False
    ) as archive:
        z = dict(archive)
    w, g, p = rebuild(z)
    return w, bellman(g, p), z["trust"]


def describe(rows):
    """Report columns are vote and two opaque partition identifiers."""
    votes = rows[:, 0]
    major = int(votes.sum() * 2 > len(rows))
    mask = votes == major
    out = []
    support = []
    for column in (1, 2):
        tags = rows[:, column]
        for group in (mask, ~mask):
            _, n = np.unique(tags[group], return_counts=True)
            freq = n / n.sum()
            out.extend((2 * float(freq.max()) - 1, 2 * float(freq @ freq) - 1))
            if group is mask:
                support.append(len(n))
    return major, np.asarray(out), np.array(support)


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -40.0, 40.0)))


def logit(p):
    return np.log(p / (1 - p))


def risk(net, x):
    return sigmoid(np.tanh(x @ net[0] + net[1]) @ net[2] + net[3][0])


def fit(seed, x, y):
    r = rng(seed, 301)
    w = [r.normal(0, 0.35, (D, H)), np.zeros(H), r.normal(0, 0.18, H), np.zeros(1)]
    m = [np.zeros_like(p) for p in w]
    v = [np.zeros_like(p) for p in w]
    curve = []
    for t in range(1, 121):
        h = np.tanh(x @ w[0] + w[1])
        z = h @ w[2] + w[3][0]
        curve.append(np.mean(np.logaddexp(0, z) - y * z))
        d = (sigmoid(z) - y) / len(x)
        back = d[:, None] * w[2] * (1 - h * h)
        for k, g in enumerate((x.T @ back, back.sum(0), h.T @ d, d.sum(keepdims=True))):
            g = g + 0.0005 * w[k]
            m[k] = 0.9 * m[k] + 0.1 * g
            v[k] = 0.999 * v[k] + 0.001 * g * g
            w[k] -= (
                0.025 * m[k] / (1 - 0.9**t) / (np.sqrt(v[k] / (1 - 0.999**t)) + 1.0e-8)
            )
    return w, np.array(curve)


def gradient(net, x, y):
    h = np.tanh(x @ net[0] + net[1])
    d = float(sigmoid(h @ net[2] + net[3][0]) - y)
    dz = d * net[2] * (1 - h * h)
    for k, g in enumerate((np.outer(x, dz), dz, h * d, d)):
        net[k] -= 0.065 * g


def likelihood(counts):
    return 1 / (1 + 3.0 ** (2 * counts - 6))


def learn(seed, archive):
    x = archive["tx"]
    r = archive["tr"]
    major = archive["tm"]
    choice = archive["tchoice"]
    delayed = archive["tdelayed"]
    test = archive["tprobe"]
    price = archive["tprice"]
    gap = archive["tgap"]
    y = (major != delayed).astype(float)
    fail = (delayed != test).astype(float)
    analytical = likelihood(r)
    ll = (
        y[:, None] * np.log(analytical) + (1 - y[:, None]) * np.log1p(-analytical)
    ).sum(0)
    prior = float(np.clip(ll[0] - ll[1], -6.0, 6.0))
    bundles = []
    for k in range(3):
        data = x if k != 1 else np.zeros_like(x)
        label, errors = y, fail
        if k == 2:
            perm = rng(seed, 302).permutation(len(y))
            label, errors = y[perm], fail[perm]
        net, curve = fit(seed, data, label)
        q = np.array(
            [
                (errors[choice == j].sum() + 1) / ((choice == j).sum() + 2)
                for j in (0, 1)
            ]
        )
        archive[f"curve{k}"] = curve
        archive[f"q{k}"] = q
        for i, p in enumerate(net):
            archive[f"net{k}_{i}"] = p
        gains = gap * (risk(net, data) - q.min())
        bundles.append((net, logit(q), bellman(gains, price)))
        archive[f"gains{k}"] = gains
    g = gap * (
        analytical @ np.array([sigmoid(prior), sigmoid(-prior)]) - archive["q0"].min()
    )
    archive.update(prior=prior, gains3=g)
    bundles.append((bundles[0][0], bundles[0][1], bellman(g, price)))
    return bundles


def bundle_id(name):
    return {"blind": 1, "shuffle": 2, "analytic": 3}.get(name, 0)


class Strategy:
    def __init__(self, name, bundle, prior, old=None):
        net, q, V = bundle
        self.name = name
        self.net = [w.copy() for w in net]
        self.q = q.copy()
        self.V = V
        self.prior = prior
        self.left = BUDGET
        self.t = 0
        self.pending = None
        if name == "v20":
            self.old = Controller(*old)

    def estimate(self, x, r):
        if self.name == "analytic":
            a = float(sigmoid(self.prior))
            return float(likelihood(r) @ np.array([a, 1 - a]))
        return float(risk(self.net, x if self.name != "blind" else np.zeros_like(x)))

    def choose(self, desc, gap, price, check, minority=1 / 3):
        if self.pending is not None or self.t >= N:
            raise RuntimeError("feedback pending or horizon reached")
        if price not in PRICES:
            raise ValueError("invalid price")
        p = int(price)
        major, x, r = desc
        q = sigmoid(self.q)
        j = int(q.argmin())
        rate = self.estimate(x, r)
        gain = (rate - q[j]) * gap
        hurdle = 0.0
        answer = major
        ask = False
        if self.name == "v20":
            from agent29 import evidence, estimates

            err = gap * np.array(
                [1 - minority, minority] if major else [minority, 1 - minority]
            )
            err = err + 0.0036

            def ranking(k):
                f = evidence(err, gap, gap, self.old.trust[k])
                return estimates(self.old.w, f)[1]

            j = max((0, 1), key=ranking)

            def service():
                vote = check(j)
                return (float(vote), float(1 - vote))

            ask, answer, self.left, _, gain, hurdle = self.old.choose(
                err, gap, gap, j, p, service
            )
        else:
            balance = self.left
            if self.name == "pace":
                balance = 12 + 108 * self.t // (N - 1) - (BUDGET - self.left)
            if balance >= p and self.name != "tie":
                if self.name not in ("pace", "myopic"):
                    row = self.V[N - self.t - 1]
                    hurdle = float(row[self.left] - row[self.left - p])
                if gain > UNIT * p + hurdle:
                    ask = True
                    self.left -= p
                    answer = int(check(j))
        channel = j if ask else -1
        self.pending = (desc, channel, answer)
        return (int(channel), int(answer), int(self.left)), (
            rate,
            *q,
            float(gain),
            float(hurdle),
        )

    def observe(self, observed):
        if self.pending is None:
            raise RuntimeError("choose first")
        (major, x, r), j, answer = self.pending
        y = int(observed[1] < observed[0])
        if self.name == "v20":
            self.old.observe(observed)
        elif self.name not in ("fixed", "tie"):
            if self.name == "analytic":
                probs = likelihood(r)
                evidence = np.log(probs if major != y else 1 - probs)
                self.prior = float(
                    np.clip(0.95 * self.prior + evidence[0] - evidence[1], -6.0, 6.0)
                )
            elif self.name != "lock_rule":
                gradient(
                    self.net,
                    x if self.name != "blind" else np.zeros_like(x),
                    float(major != y),
                )
            if j >= 0 and self.name != "lock_source":
                self.q[j] += 1.6 * (float(answer != y) - float(sigmoid(self.q[j])))
        self.pending = None
        self.t += 1
