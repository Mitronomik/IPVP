"""Observation-only wrapper for the two v0.22 mechanisms."""

import numpy as np
from learn32 import PREV, D, decode, context, forward, age, expose  # noqa: F401
from agent31 import (  # noqa: F401
    rng,
    BUDGET,
    PRICES,
    N,
    UNIT,
    Policy,
    load,
    backbone,
    save,
    source,
    timeline,
    world,
    describe,
    bellman,
    standard,
    features,
    risk,
    sigmoid,
    PRIOR,
    EPS,
)

SEEDS = (2710101, 2720101, 2730101)
JOBS = [s + i for s in SEEDS for i in range(10)]
METHODS = (
    "review",
    "off",
    "replace",
    "v22",
    "mismatch",
    "no_test",
    "sham",
    "no_past",
    "update",
    "eight",
)
PATHS = ("A", "U", "G", "D", "R", "B", "C", "P", "H")
NEURAL = {"review", "no_test", "sham", "no_past"}


def advice(p, q, g, c, v):
    return standard(p, q, g, c), v > c


class Review:
    def __init__(self, name, net, q, w, V, actor):
        if name not in METHODS:
            raise ValueError(name)
        self.name = name
        self.base = Policy(
            {"v22": "repair", "mismatch": "mismatch"}.get(name, "off"), net, q, w, V
        )
        self.model = decode(actor)
        self.actor = actor
        self.x = np.zeros(D)
        self.history = []
        self.since = 0
        self.rate = None
        self.pending = None
        self.last_log = None

    def add(self, value, kind):
        expose(self.x, float(value), kind)
        self.history = (self.history + [float(value)])[-8:]
        self.since = 0

    def choose(self, desc, gap, price, check, audit, fee=1, propose=advice):
        b = self.base
        if self.pending is not None or b.t >= N:
            raise RuntimeError("feedback pending or horizon reached")
        if price not in PRICES or fee not in (1, 3) or not np.isfinite(gap) or gap < 0:
            raise ValueError("invalid offer")
        major, x, _ = desc
        q = sigmoid(b.q)
        j = int(q.argmin())
        p = float(risk(b.net, x))
        row = b.V[N - b.t - 1]
        feasible = price <= b.left

        def charge(n):
            return (
                float(UNIT * n + (row[b.left] - row[b.left - n]))
                if n <= b.left
                else UNIT * n
            )

        cost = charge(price)
        a, h, c, d = b.w
        value = float(
            (np.tanh(features(p, q[j], gap) @ a + h) @ c + d[0]) * (gap + EPS)
        )
        primary, alt = propose(p, q[j], gap, cost, value)
        primary, alt = int(feasible and primary), int(feasible and alt)
        candidate = alt and not primary
        permitted = bool(candidate and price + fee <= b.left)
        buy = alt
        observed = -1
        ask_score = buy_score = 0.0
        pairs = [-1, -1]
        self.since += 1
        age(self.x, 1)
        self.x[:5] = context(p, gap, value, cost, charge(fee))
        self.x[-2:] = 0.0
        if self.name == "no_past":
            self.x[5:-2] = 0.0
        if self.name == "off":
            buy = primary
        elif self.name in ("v22", "mismatch"):
            buy = alt if b.gate[primary] > 0 else primary
        elif candidate:
            ask = False
            if self.name in NEURAL:
                ask_score = float(forward(self.model, self.x)[0, 0])
                ask = self.name != "no_test" and ask_score > 0.0
            elif self.name == "eight":
                ask = (
                    not self.history
                    or self.since >= 16
                    or (self.history[-1] > 0.5 and self.since >= 2)
                )
            if ask and permitted:
                observed = audit(j)
                if observed not in range(5):
                    raise ValueError("invalid test")
                b.left -= fee
                self.x[-2:] = 1, observed / 2 - 1
            if self.name in NEURAL:
                buy_score = float(forward(self.model, self.x)[0, 1])
                buy = int(buy_score > 0)
                if observed >= 0:
                    twins = np.tile(self.x, (2, 1))
                    twins[:, -1] = [-1.0, 0.0]
                    pairs = list((forward(self.model, twins)[:, 1] > 0).astype(int))
            if observed >= 0:
                self.add(observed / 4, 1)
            if self.name == "eight":
                avg = (
                    observed / 4
                    if observed >= 0
                    else np.mean(self.history)
                    if self.history
                    else q[j]
                )
                buy = int(standard(p, avg, gap, cost))
            elif self.name == "update":
                buy = int(
                    standard(p, q[j] if self.rate is None else self.rate, gap, cost)
                )
        if buy:
            ans = check(j)
            if ans not in (0, 1):
                raise ValueError("invalid response")
            b.left -= price
        else:
            ans = major
        ch = j if buy else -1
        b.pending = major, x, ch, ans, primary, alt, cost, gap, q[j]
        self.pending = ch, ans, q[j]
        self.last_log = (p, q[j], cost, value, ask_score, buy_score, *b.gate)
        return (
            ch,
            int(ans),
            int(b.left),
            primary,
            alt,
            int(observed),
            *pairs,
        ), self.last_log

    def observe(self, loss):
        if self.pending is None:
            raise RuntimeError("choose first")
        ch, ans, q = self.pending
        self.base.observe(loss)
        if ch >= 0:
            err = float(ans != int(loss[1] < loss[0]))
            self.add(err, -1)
            self.rate = 0.7 * (q if self.rate is None else self.rate) + 0.3 * err
        self.pending = None

    def state(self):
        if self.pending is not None:
            raise RuntimeError("feedback pending")
        b = self.base
        return np.r_[
            b.t,
            b.left,
            b.last,
            b.gate,
            self.x,
            self.since,
            -1 if self.rate is None else self.rate,
            [-1.0] * (8 - len(self.history)),
            self.history,
        ]
