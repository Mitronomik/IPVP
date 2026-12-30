"""IPVP-D 0.18. Predict the value of leaving a repeated operation family."""

from pathlib import Path
import sys
import numpy as np

PREV = Path(__file__).resolve().parents[1] / "D-open-26-20261229"
sys.path.append(str(PREV))
from agent26 import (  # noqa: E402,F401
    Player,
    Agent,
    load,
    values,
    rng,
    known,
    CAP,
    PATHS,
    Task,
    world,
    damage,
    advance,
    save,
)  # noqa: E402,F401
from stalls26 import Guard  # noqa: E402,F401

METHODS = ("progress", "counts", "shuffle", "v17", "guard", "switch", "v16", "wait")
FAMILIES = ("check", "recall", "repair", "grow")
FAM = (0, 1, 2, 0, 3)
OPS = (3, 1, 2, 4)
SEEDS = (2210101, 2220101, 2230101)
JOBS = [s + i for s in SEEDS for i in range(10)]
THRESHOLD = 0.005
WIDTH = 24
HIDDEN = 16


def models(seed):
    file = PREV / "raw" / f"life{seed-100000}.npz"
    with np.load(file, allow_pickle=False) as z:
        return load(z, "round1_0_"), load(z, "v16")


def fit(seed, x, y):
    # Same 24-16-1 architecture and Adam procedure for all ablations.
    r = rng(seed, 271)
    w = [
        r.normal(0, 0.18, (WIDTH, HIDDEN)),
        np.zeros(HIDDEN),
        r.normal(0, 0.025, HIDDEN),
        np.zeros(1),
    ]
    m = [np.zeros_like(p) for p in w]
    v = [np.zeros_like(p) for p in w]
    curve = []
    for epoch in range(1, 101):
        h = np.tanh(x @ w[0] + w[1])
        err = h @ w[2] + w[3] - y
        curve.append(np.mean(err**2))
        d = 2 * err / len(x)
        back = d[:, None] * w[2] * (1 - h * h)
        for k, g in enumerate((x.T @ back, back.sum(0), h.T @ d, d.sum(keepdims=True))):
            g = g + 0.001 * w[k]
            m[k] = 0.9 * m[k] + 0.1 * g
            v[k] = 0.999 * v[k] + 0.001 * g * g
            w[k] -= (
                0.005
                * m[k]
                / (1 - 0.9**epoch)
                / (np.sqrt(v[k] / (1 - 0.999**epoch)) + 1e-8)
            )
    return w, np.array(curve)


def estimate(w, x, counts=False):
    if counts:
        x = x.copy()
        x[..., 10:] = 0
    return np.tanh(x @ w[0] + w[1]) @ w[2] + w[3][0]


class Monitor(Player):
    def __init__(self, seed, base, policy="progress", net=None):
        super().__init__(seed, "long", base)
        self.policy = policy
        self.net = net
        self.recent = []
        self.past = []
        self.review = None
        self.info_before = None

    def alternative(self, ctx, op, u):
        other = [k for k in ctx[1] if FAM[k] != FAM[op]]
        if not other:
            return None
        # The wait heuristic's choice, using only the supplied context.
        x, valid, _, _, score = ctx
        if 1 in valid and score >= 2:
            alt = 1
        elif 4 in valid and x[2] >= 0.5:
            alt = 4
        elif 2 in valid and x[3] >= 0.25:
            alt = 2
        else:
            alt = 3
        if alt not in other:
            pred = values(self.weights, x)
            alt = min(other, key=lambda k: pred[k])
        return alt

    def features(self, ctx, op, alt):
        family = FAM[op]
        p = self.past
        old = p[:-8] or p
        now = p[-8:]

        def avg(seq, i):
            return sum(v[i] for v in seq) / max(1, len(seq))

        one = [float(family == i) for i in range(4)]
        two = [float(FAM[alt] == i) for i in range(4)]
        x = (
            one
            + two
            + [self.recent[-3:].count(family) / 3, self.recent.count(family) / 8]
        )
        x.extend([avg(now, i) for i in range(5)])
        x.extend([avg(old, i) - avg(now, i) for i in (0, 1, 2)])
        x.extend(
            [
                len({v[5] for v in now}) / 8,
                len({v[6] for v in now}) / 8,
                len({(v[5], v[7]) for v in now}) / 8,
                ctx[0][6],
                len(self.maps) / CAP,
                ctx[0][9],
            ]
        )
        assert len(x) == WIDTH
        return np.array(x)

    def decide(self, context, u):
        if getattr(self, "force", None) is not None:
            return super().decide(context, u)
        op = Agent.decide(self, context, u)
        if self.policy == "pass" or FAM[op] not in self.recent[-3:]:
            return op
        alt = self.alternative(context, op, u)
        if alt is None:
            return op
        x = self.features(context, op, alt)
        value = (
            1.0
            if self.policy == "switch"
            else float(estimate(self.net, x, self.policy == "counts"))
        )
        self.review = (op, alt, value)
        return alt if value >= THRESHOLD else op

    def choose(self, query, coin, u):
        self.review = None
        move = super().choose(query, coin, u)
        if move[3] >= 0:
            self.recent = (self.recent + [FAM[move[3]]])[-8:]
        self.info_before = (
            int(query),
            move[1],
            self.active,
            int(known(self.maps[self.active]).sum()),
        )
        return move

    def observe(self, observed, base):
        q, probe, j, n = self.info_before
        fresh = not any(p[5] == q and p[7] == probe for p in self.past)
        super().observe(observed, base)
        self.info_before = None
        a, b = [min(1.0, err / max(0.01, base)) for err in observed]
        update = int(known(self.maps[j]).sum()) - n
        self.past = (
            self.past + [(a, b, float(a > 0.35), float(fresh), update, q, j, probe)]
        )[-16:]


def agents(seed, base, old, nets):
    return [Monitor(seed, base, METHODS[k], nets[k]) for k in range(3)] + [
        Player(seed, "long", base),
        Guard(seed, base),
        Monitor(seed, base, "switch"),
        Player(seed, "long", old),
        Player(seed, "wait"),
    ]
