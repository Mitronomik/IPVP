"""IPVP-D 0.4. Graph and decision code, isolated from the simulated law."""

from pathlib import Path
from copy import deepcopy
import sys
import numpy as np

PREV = Path(__file__).resolve().parents[1] / "D-open-12-20261228"
sys.path.append(str(PREV))
from agent12 import Adam, decide, KEYS  # noqa:E402
from agent11 import create, hidden  # noqa:E402
from lab10 import solve, rng  # noqa:E402

OPS = ("keep", "wide", "layer", "module")
PRICE = 0.01
POLICIES = (
    "agent",
    "small",
    "large",
    "scheduled",
    "width_only",
    "no_memory",
    "ban",
    "no_layer",
    "no_module",
)


def forward_block(kind, w, x, h):
    if kind == 1:
        return np.tanh(x @ w[:4] + w[4])
    if kind == 2:
        return np.sin(h @ w[:-1] + w[-1])
    if kind == 3:
        return (x @ w[:4]) * (x @ w[4:])
    raise ValueError(kind)


def gradients(kind, w, c, x, h, y):
    z = forward_block(kind, w, x, h)
    all_h = np.column_stack([h, z])
    err = all_h @ c - y
    d = 2 * err / err.size
    dz = d @ c[-4:].T
    if kind == 3:
        dw = np.vstack([x.T @ (dz * (x @ w[4:])), x.T @ (dz * (x @ w[:4]))])
    else:
        if kind == 1:
            src = x
            da = dz * (1 - z * z)
        else:
            src = h
            da = dz * np.cos(h @ w[:-1] + w[-1])
        dw = np.vstack([src.T @ da, da.sum(0)])
    return [dw, all_h.T @ d], float(np.mean(err**2))


class Graph:
    def __init__(self):
        self.base = create(0)
        self.blocks = []
        self.c = np.zeros((4, 2))

    def features(self, x, off=None):
        h = hidden(self.base, x)
        for i, (kind, w) in enumerate(self.blocks):
            z = forward_block(kind, w, x, h)
            if i == off:
                z.fill(0.0)
            h = np.column_stack([h, z])
        return h

    def predict(self, x, off=None):
        return self.features(x, off) @ self.c

    def fit(self, x, y):
        self.c = solve(self.features(x), y)
        return self

    def branch(self, kind, x, y, r):
        """One new block, Adam through the selected operation, then an exact head."""
        if kind not in (1, 2, 3) or len(self.blocks) >= 2:
            raise ValueError("outside this trial's graph budget")
        m = deepcopy(self)
        h = m.features(x)
        if kind == 3:
            w = r.normal(0, 0.7, (8, 4))
        elif kind == 2:
            w = r.normal(0, 1.3, (h.shape[1] + 1, 4))
            w[:4] *= 6
            w[-1] *= 0.4
        else:
            w = r.normal(0, 1.5, (5, 4))
            w[-1] *= 0.4
        m.blocks.append((int(kind), w))
        m.fit(x, y)
        opt = Adam([w, m.c], 0.04)
        curve = []
        for _ in range(24):
            g, e = gradients(kind, w, m.c, x, h, y)
            curve.append(e)
            opt.step(g)
        m.fit(x, y)
        return m, np.array(curve)

    def shape(self):
        depth = 1
        edges = 4  # nonzero diagonal of the four original directions
        params = self.c.size
        for kind, w in self.blocks:
            if kind == 2:
                depth += 1
            edges += w.size - (0 if kind == 3 else 4)
            params += w.size
        return [
            4 + 4 * len(self.blocks),
            depth,
            sum(k == 3 for k, _ in self.blocks),
            edges + self.c.size,
            params,
        ]

    def state(self):
        return dict(blocks=[[k, w.tolist()] for k, w in self.blocks], c=self.c.tolist())

    @classmethod
    def load(cls, state):
        obj = cls()
        obj.blocks = [(k, np.array(w)) for k, w in state["blocks"]]
        obj.c = np.array(state["c"])
        return obj


def mse(m, x, y):
    return float(np.mean((m.predict(x) - y) ** 2))


def signature(m, x, y):
    err = m.predict(x) - y
    return np.array(
        [
            np.mean(err**2),
            np.mean(abs(err)),
            np.max(abs(err)),
            np.mean(np.linalg.norm(err, axis=1)),
            np.linalg.norm(err.mean(0)),
        ]
    )


def remember(kind, desc, x, y, u, v, r):
    m = Graph().fit(x, y)
    other, _ = m.branch(kind, x, y, r)
    gap = mse(other, u, v) + PRICE - mse(m, u, v)
    return dict(
        kind=int(kind), desc=desc.tolist(), sig=signature(m, x, y).tolist(), gap=gap
    )


def signals(memory, desc, sig):
    return np.r_[
        memory["kind"] == 2,
        sig,
        memory["sig"],
        memory["gap"],
        float(memory["gap"] > 0),
        abs(desc - np.array(memory["desc"])),
    ]


def allow(net, f):
    return decide(net, f)[0] == 1


class Developer:
    def __init__(self, x, y, desc, memory, net, policy, seed):
        self.x, self.y = x.copy(), y.copy()
        self.graph = Graph().fit(x, y)
        self.desc, self.memory, self.net = desc.copy(), deepcopy(memory), net
        self.policy, self.seed = policy, int(seed)
        self.history = []
        self.probes = 0
        if policy not in POLICIES:
            raise ValueError(policy)
        if policy == "large":
            for j in range(2):
                self.graph, _ = self.graph.branch(1, x, y, rng(seed, 150, j, 1))
                self.probes += 1

    def options(self):
        op = self.memory["kind"]
        f = signals(self.memory, self.desc, signature(self.graph, self.x, self.y))
        veto = self.memory["gap"] > 0 and not allow(self.net, f)
        acts = dict(
            small=[0],
            large=[0],
            scheduled=[1],
            width_only=[0, 1],
            no_layer=[0, 1, 3],
            no_module=[0, 1, 2],
        ).get(self.policy, [0, 1, 2, 3])
        if (self.policy == "ban" and self.memory["gap"] > 0) or (
            self.policy in ("agent", "no_layer", "no_module") and veto
        ):
            acts = [a for a in acts if a != op]
        return acts, veto

    def step(self, u, v):
        t = len(self.history)
        if t >= 2 or u.shape != (24, 4) or v.shape != (24, 2):
            raise ValueError("invalid review or exhausted budget")
        acts, veto = self.options()
        candidates = {0: deepcopy(self.graph)}
        scores = np.full(4, np.inf)
        for a in acts:
            if a:
                candidates[a], _ = self.graph.branch(
                    a, self.x, self.y, rng(self.seed, 150, t, a)
                )
                self.probes += 1
            scores[a] = mse(candidates[a], u, v) + PRICE * (a != 0)
        chosen = int(np.argmin(scores))
        self.x = np.vstack([self.x, u])
        self.y = np.vstack([self.y, v])
        old = candidates[0].fit(self.x, self.y)
        self.graph = candidates[chosen].fit(self.x, self.y)
        self.history.append(
            dict(
                action=chosen,
                veto=bool(veto),
                scores=[float(q) if np.isfinite(q) else None for q in scores],
            )
        )
        return old

    def state(self):
        return dict(
            x=self.x.tolist(),
            y=self.y.tolist(),
            graph=self.graph.state(),
            desc=self.desc.tolist(),
            memory=deepcopy(self.memory),
            policy=self.policy,
            seed=self.seed,
            history=deepcopy(self.history),
            probes=self.probes,
        )

    @classmethod
    def load(cls, state, net):
        obj = cls.__new__(cls)
        for k in ("memory", "seed", "policy", "history", "probes"):
            setattr(obj, k, deepcopy(state[k]))
        obj.x, obj.y, obj.desc = [np.array(state[k]) for k in ("x", "y", "desc")]
        obj.graph = Graph.load(state["graph"])
        obj.net = net
        return obj


def load_gate(path, prefix="full_"):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[prefix + k] for k in KEYS}
