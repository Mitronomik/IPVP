"""IPVP-D 0.5. Persistent graph, task heads, routing and shared consolidation."""

from pathlib import Path
import sys
from itertools import combinations
from dataclasses import dataclass
import numpy as np

PREV = Path(__file__).resolve().parents[1] / "D-open-13-20261228"
sys.path.append(str(PREV))
from agent13 import Graph, Adam, forward_block, solve, rng  # noqa: E402

POLICIES = (
    "agent",
    "small",
    "large",
    "scheduled",
    "scratch",
    "single",
    "separate",
    "random",
)
BLOCK_COST = 0.003
CREATE_COST = 0.010
BASE = Graph()


def new_block(x, y, seed):
    model, curve = BASE.branch(3, x[:32], y[:32], rng(seed, 161))
    return model.blocks[0][1].copy(), curve


def block(x, w):
    return forward_block(3, w, x, None)


def features(x, ids, bank, off=None):
    cols = [BASE.features(x)]
    for k in ids:
        cols.append(block(x, bank[k]) if k != off else np.zeros((len(x), 4)))
    return np.column_stack(cols)


def loss(p, y):
    return float(np.mean((p - y) ** 2))


@dataclass
class Skill:
    x: np.ndarray
    y: np.ndarray
    ids: tuple
    c: np.ndarray

    @classmethod
    def fitted(cls, x, y, ids, bank):
        return cls(x, y, tuple(ids), solve(features(x, ids, bank), y))

    def predict(self, x, bank, off=None):
        return features(x, self.ids, bank, off) @ self.c


def review(x, y, ids, bank):
    h = features(x, ids, bank)
    return loss(h[32:] @ solve(h[:32], y[:32]), y[32:])


def compress(bank, skills, a, b, out):
    """Fit one shared representation with a separate readout per affected skill."""
    relevant = {i: t for i, t in enumerate(skills) if a in t.ids or b in t.ids}
    if not relevant or a == b or out in bank:
        raise ValueError("invalid merge")
    trial = {k: w for k, w in bank.items() if k not in (a, b)}
    w = bank[a].copy()
    trial[out] = w
    routes = {
        i: tuple(k for k in t.ids if k not in (a, b)) + (out,)
        for i, t in relevant.items()
    }
    heads = {
        i: solve(features(t.x[:32], routes[i], trial), t.y[:32])
        for i, t in relevant.items()
    }
    opt = Adam([w, *heads.values()], 0.04)
    curve = []
    for _ in range(24):
        dw = np.zeros_like(w)
        grads = []
        errors = []
        for i, t in relevant.items():
            x = t.x[:32]
            h = features(x, routes[i], trial)
            e = h @ heads[i] - t.y[:32]
            errors.append(np.mean(e**2))
            d = 2 * e / (e.size * len(heads))
            dz = d @ heads[i][-4:].T
            dw[:4] += x.T @ (dz * (x @ w[4:]))
            dw[4:] += x.T @ (dz * (x @ w[:4]))
            grads.append(h.T @ d)
        opt.step([dw, *grads])
        curve.append(float(np.mean(errors)))
    new = list(skills)
    delta = []
    for i, t in relevant.items():
        delta.append(review(t.x, t.y, routes[i], trial) - review(t.x, t.y, t.ids, bank))
        new[i] = Skill.fitted(t.x, t.y, routes[i], trial)
    accept = bool(max(delta) <= 0.010 and np.mean(delta) <= 0.003)
    return dict(
        bank=trial,
        skills=new,
        accept=accept,
        delta=delta,
        curve=curve,
        affected=list(relevant),
        pair=[a, b],
        out=out,
    )


def nearest(bank, latest, x):
    def space(w):
        return np.linalg.qr(block(x, w), mode="reduced")[0]

    q = space(bank[latest])
    return max(
        (k for k in bank if k != latest),
        key=lambda k: np.sum((q.T @ space(bank[k])) ** 2),
    )


class Agent:
    def __init__(self, seed, policy="agent"):
        if policy not in POLICIES:
            raise ValueError(policy)
        self.seed = int(seed)
        self.policy = policy
        self.bank = {}
        self.skills = []
        self.history = []
        self.serial = 0
        if policy == "large":
            self.bank = {i: rng(seed, 162, i).normal(0, 0.7, (8, 4)) for i in range(3)}
            self.serial = 3

    def options(self):
        p = self.policy
        keys = list(self.bank)
        if p == "small":
            return [()]
        if p == "large":
            return [tuple(keys)]
        if p == "scheduled":
            return [(-1,)]
        if p == "random":
            return (
                [(int(rng(self.seed, 163, len(self.skills)).choice(keys)),)]
                if keys
                else [(-1,)]
            )
        routes = [(), (-1,)]
        if p != "scratch":
            routes.extend((i,) for i in keys)
            if p != "single":
                routes.extend(combinations(keys, 2))
        return routes

    def observe(self, x, y, candidate_seed):
        if len(self.skills) >= 14 or x.shape != (48, 4) or y.shape != (48, 2):
            raise ValueError("outside observation budget")
        x, y = x.copy(), y.copy()
        w, curve = new_block(x, y, candidate_seed)
        pool = {**self.bank, -1: w}
        routes = self.options()
        errors = [review(x, y, ids, pool) for ids in routes]
        cost = [len(ids) * BLOCK_COST + CREATE_COST * (-1 in ids) for ids in routes]
        j = int(np.argmin(np.add(errors, cost)))
        ids = routes[j]
        made = -1 in ids
        if made:
            latest = self.serial
            self.serial += 1
            self.bank[latest] = w
            ids = (latest,)
        skill = Skill.fitted(x, y, ids, self.bank)
        self.skills.append(skill)
        before = self.bank.copy()
        merge = None
        if made and len(self.bank) > 1 and self.policy in ("agent", "single"):
            old = nearest(self.bank, latest, np.vstack([t.x[:32] for t in self.skills]))
            merge = compress(self.bank, self.skills, old, latest, self.serial)
            if merge["accept"]:
                self.serial += 1
                self.bank, self.skills = merge["bank"], merge["skills"]
        self.history.append(
            dict(
                ids=list(ids),
                created=made,
                seed=int(candidate_seed),
                options=len(routes),
                cost=cost[j],
                validation=errors[j],
                merge=None
                if merge is None
                else {
                    k: merge[k] for k in ("pair", "out", "affected", "accept", "delta")
                },
            )
        )
        assert len(self.bank) <= 14
        return dict(
            before=before,
            skill=skill,
            merge=merge,
            curve=curve,
            fresh=w,
            routes=routes,
            validation=errors,
        )

    def state(self):
        return dict(
            seed=self.seed,
            policy=self.policy,
            serial=self.serial,
            history=self.history,
            bank={str(k): w.tolist() for k, w in self.bank.items()},
            skills=[
                dict(x=t.x.tolist(), y=t.y.tolist(), ids=list(t.ids), c=t.c.tolist())
                for t in self.skills
            ],
        )

    @classmethod
    def load(cls, state):
        a = cls(state["seed"], state["policy"])
        a.serial = state["serial"]
        a.history = list(state["history"])
        a.bank = {int(k): np.array(w) for k, w in state["bank"].items()}
        a.skills = [
            Skill(np.array(t["x"]), np.array(t["y"]), tuple(t["ids"]), np.array(t["c"]))
            for t in state["skills"]
        ]
        return a
