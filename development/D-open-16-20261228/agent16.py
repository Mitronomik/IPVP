"""IPVP-D v0.7. No simulator, world labels or task-boundary input."""

from dataclasses import dataclass
from pathlib import Path
from itertools import combinations
import sys
import numpy as np

PREV = Path(__file__).resolve().parents[1] / "D-open-15-20261228"
sys.path.append(str(PREV))
from agent15 import (  # noqa: E402
    BASE,
    waves,
    solve,
    loss,
    fit_cost,
    forward_cost,
    decide,
    KEYS as KEYS,
    rng as rng,
    mlp as mlp,
)

GROUPS = (
    "learned",
    "scratch",
    "whole",
    "blind",
    "heuristic",
    "no_link",
    "small",
    "large",
    "scheduled",
)
RATE, SPACE = 80000, 12000
FIXED = {"small": 3, "large": 16}


def interaction(z, pair):
    a, b = pair
    return (z[:, a, :, None] * z[:, b, None, :]).reshape(len(z), 4)


@dataclass
class Graph:
    keys: tuple
    w: np.ndarray
    src: tuple
    edge: tuple = ()

    @property
    def width(self):
        return len(self.w)

    def cost(self):
        return self.w.size + 2 * len(self.keys) + len(self.edge) + 2

    def predict(self, x, off=None):
        h = BASE.features(x)
        if not self.keys:
            return h @ self.w
        z = waves(x, self.keys).reshape(len(x), -1, 2)
        if off in self.keys:
            z[:, self.keys.index(off)] = 0
        parts = [h, z.reshape(len(x), -1)]
        if self.edge:
            parts.append(
                interaction(z, self.edge) if off != "link" else np.zeros((len(x), 4))
            )
        return np.column_stack(parts) @ self.w

    def block(self, j):
        i = 4 + 2 * j
        return self.w[i : i + 2]

    def dump(self):
        return [list(self.keys), self.w.tolist(), list(self.src), list(self.edge)]

    @classmethod
    def load(cls, d):
        return cls(tuple(d[0]), np.array(d[1]), tuple(d[2]), tuple(d[3]))


def blank(k):
    return Graph(tuple(range(k)), np.zeros((4 + 2 * k, 2)), (0,) * k)


def evidence(z, target, prior, fresh):
    """Evidence about the residual contribution of one key only."""
    a = z @ prior
    b = z @ fresh
    split = len(z) * 2 // 3
    e = target - a
    f = target - b
    v = [
        np.mean(t * t)
        for t in (target, a, b, a - b, e, f, e[:split], e[split:], f[split:])
    ]
    return np.r_[
        np.log(np.array(v) + 1e-6),
        np.log((v[4] + 1e-6) / (v[5] + 1e-6)),
        np.sum(prior * fresh) / (np.linalg.norm(prior) * np.linalg.norm(fresh) + 1e-8),
        1 / np.sqrt(len(z)),
    ]


class Exhausted(Exception):
    pass


class Agent:
    def __init__(self, mode, net=None, rate=RATE, space=SPACE):
        if mode not in GROUPS:
            raise ValueError(mode)
        self.mode = mode
        self.net = net if mode in ("learned", "no_link") else None
        if mode in ("learned", "no_link") and net is None:
            raise ValueError("controller required")
        self.rate, self.space = rate, space
        self.g = blank(FIXED.get(mode, 0))
        self.bank = []
        self.buf = []
        self.err = []
        self.t = self.used = self.skips = self.age = self.since = self.last = 0
        self.active = False
        self.peak = self.storage()
        if self.peak > space or rate < forward_cost(1, self.g.width):
            raise ValueError("insufficient budget")

    def storage(self):
        return (
            24
            + 6 * len(self.buf)
            + len(self.err)
            + self.g.cost()
            + sum(g.cost() + 1 for _, g in self.bank)
            + (sum(w.size for w in self.net.values()) if self.net else 0)
        )

    def reserve(self):
        while self.storage() > self.space and self.bank:
            self.bank.pop(0)
        if self.storage() > self.space:
            raise RuntimeError("state budget")
        self.peak = max(self.peak, self.storage())

    def pay(self, cost):
        if self.used + cost > self.t * self.rate:
            raise Exhausted
        self.used += cost

    def least(self, h, y):
        self.pay(fit_cost(*h.shape) + forward_cost(*h.shape))
        return solve(h, y)

    def route(self, x, y):
        """Sparse proposal from residuals. Locks of old blocks affect the final joint fit."""
        n = len(x)
        b = BASE.features(x)
        if self.mode in FIXED:
            k = FIXED[self.mode]
            h = np.column_stack([b, waves(x, range(k))])
            return Graph(tuple(range(k)), self.least(h, y), (0,) * k)
        quota = self.t // 64 if self.mode == "scheduled" else max(1, self.age // 5)
        limit = max(16, 2 * ((self.age + 7) // 8), quota)
        self.pay(20 * n * limit)
        z = waves(x, range(limit)).reshape(n, limit, 2)
        keys = []
        h = b
        w = self.least(h, y)
        # Historical blocks compete with new features for entry into the sparse graph.
        past = (
            [
                (k, g.block(i))
                for _, g in self.bank
                for i, k in enumerate(g.keys)
                if k < limit
            ]
            if self.mode not in ("whole", "scratch", "scheduled")
            else []
        )
        if past:
            self.pay(len(past) * 20 * n)
            ids = np.array([k for k, _ in past])
            bank = np.stack([z[:, k] @ w0 for k, w0 in past])
            power = np.sum(bank**2, axis=(1, 2))
        while len(keys) < quota:
            resid = y - h @ w
            if self.mode != "scheduled" and np.mean(resid**2) < 0.012:
                break
            self.pay(8 * n * limit)
            score = ((z.reshape(n, -1).T @ resid) ** 2).reshape(limit, 4).sum(1)
            if past:
                self.pay(4 * n * len(past))
                gain = 2 * np.sum(bank * resid, axis=(1, 2)) - power
                bonus = np.zeros(limit)
                np.maximum.at(bonus, ids, gain)
                score += 0.5 * n * bonus
            score[keys] = -1
            j = int(score.argmax())
            hn = np.column_stack([h, z[:, j]])
            wn = self.least(hn, y)
            if self.mode != "scheduled" and loss(hn @ wn, y) > loss(h @ w, y) - 0.007:
                break
            keys.append(j)
            h, w = hn, wn
        edge = ()
        if self.mode != "no_link" and n >= 24 and loss(h @ w, y) > 0.012:
            cut = n * 2 // 3

            def score_link(d):
                c = self.least(d[:cut], y[:cut])
                self.pay(forward_cost(n - cut, d.shape[1]))
                return loss(d[cut:] @ c, y[cut:])

            best = score_link(h) - 0.009
            for i, j in combinations(range(len(keys)), 2):
                if keys[i] % 2 == keys[j] % 2:
                    continue
                self.pay(4 * n)
                d = np.column_stack([h, interaction(z, (keys[i], keys[j]))])
                score = score_link(d)
                if score < best:
                    best, edge = score, (i, j)
            if edge:
                h = np.column_stack([h, interaction(z, (keys[edge[0]], keys[edge[1]]))])
                w = self.least(h, y)
        src = [0] * len(keys)
        if self.mode in ("whole", "scratch", "scheduled") or not self.bank:
            return Graph(tuple(keys), w, tuple(src), edge)
        # Compare all historical versions of a feature, even after a sign reversal.
        free = np.ones(len(w), bool)
        target = y - h @ w
        part = y.copy()
        for i, k in enumerate(keys):
            versions = [
                (s, g.block(g.keys.index(k))) for s, g in self.bank if k in g.keys
            ]
            if not versions:
                continue
            self.pay(len(versions) * 12 + 32 * n)
            sl = slice(4 + 2 * i, 6 + 2 * i)
            cur = w[sl]
            s, old = min(versions, key=lambda v: np.sum((v[1] - cur) ** 2))
            r = target + z[:, k] @ cur
            if self.net:
                self.pay(48 * 14 + 150)
                use = decide(self.net, evidence(z[:, k], r, old, cur))[0] == 1
            elif self.mode == "heuristic":
                use = loss(z[:, k] @ old, r) <= loss(z[:, k] @ cur, r) + 0.01
            else:
                use = True
            if use:
                src[i] = s
                w[sl] = old
                free[sl] = False
                part -= z[:, k] @ old
        if any(src):
            w[free] = self.least(h[:, free], part)
        return Graph(tuple(keys), w, tuple(src), edge)

    def adapt(self):
        data = np.asarray(self.buf)
        x, y = data[:, :4], data[:, 4:]
        if self.mode == "whole" and self.bank and self.age <= 18:
            self.pay(sum(forward_cost(6, g.width) for _, g in self.bank))
            err, s, g = min(
                (loss(g.predict(x[-6:]), y[-6:]), s, g) for s, g in self.bank
            )
            if err <= 0.025:
                return Graph(g.keys, g.w.copy(), (s,) * len(g.keys), g.edge)
            if self.age < 12:
                return None
        return self.route(x, y)

    def step(self, x, y):
        self.t += 1
        self.pay(forward_cost(1, self.g.width))
        pred = self.g.predict(x[None])[0]
        self.buf = (self.buf + [np.r_[x, y]])[-128:]
        self.err = (self.err + [float(np.mean((pred - y) ** 2))])[-32:]
        self.age += 1
        self.since += 1
        alarm = (
            self.active
            and len(self.err) >= 20
            and sum(self.err[-6:]) / 6
            > max(0.055, 3.5 * sum(self.err[:-6]) / (len(self.err) - 6))
        )
        saved = False
        if alarm:
            if self.mode not in ("scratch", "small", "large", "scheduled"):
                self.bank.append((self.t, self.g))
                saved = True
            self.buf = self.buf[-1:]
            self.err = []
            self.last = 0
            self.age = self.since = 1
            self.active = False
            self.g = blank(
                FIXED.get(self.mode, self.t // 64 if self.mode == "scheduled" else 0)
            )
        self.reserve()
        need = not self.active and (
            self.age >= 12 or (self.mode == "whole" and self.bank and self.age >= 6)
        )
        refresh = (
            self.active
            and self.since >= 6
            and (sum(self.err[-6:]) / 6 > 0.009 or self.age >= 2 * self.last)
        )
        scheduled = self.mode == "scheduled" and self.t % 64 == 0
        changed = False
        if need or refresh or scheduled:
            try:
                new = self.adapt()
                if new is not None:
                    if (
                        new.cost()
                        + self.storage()
                        - self.g.cost()
                        - sum(g.cost() + 1 for _, g in self.bank)
                        > self.space
                        or forward_cost(1, new.width) > self.rate
                    ):
                        raise Exhausted
                    self.g = new
                    if not self.active:
                        self.err = []
                    self.active = changed = True
                    self.last = self.age
                self.since = 0
            except Exhausted:
                self.skips += 1
        self.reserve()
        return pred, (alarm, saved, changed)

    def state(self):
        return {
            **{
                k: v
                for k, v in vars(self).items()
                if k not in ("net", "buf", "g", "bank")
            },
            "g": self.g.dump(),
            "bank": [[s, g.dump()] for s, g in self.bank],
            "buf": [r.tolist() for r in self.buf],
        }

    @classmethod
    def load(cls, state, net):
        obj = cls(state["mode"], net, state["rate"], state["space"])
        for k, v in state.items():
            if k not in ("g", "bank", "buf"):
                setattr(obj, k, list(v) if k == "err" else v)
        obj.g = Graph.load(state["g"])
        obj.bank = [(s, Graph.load(g)) for s, g in state["bank"]]
        obj.buf = [np.array(r) for r in state["buf"]]
        obj.reserve()
        return obj
