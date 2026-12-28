"""IPVP-D Open, integrated agent v0.1. No simulator, regime or test targets inside Agent."""

from copy import deepcopy
import numpy as np
from lab10 import Model, Policy, ACTIONS, rng, solve, features, predict, PRICE, BUDGET

MODES = ("integrated", "fixed4", "fixed16", "scheduled", "heuristic")


def create(seed):
    m = Model(4, rng(seed, 110))
    m.core.A = 0.3 * np.eye(4)
    for a in (m.core.B, m.core.b, m.core.C, m.core.c):
        a.fill(0)
    return m


def resize(model, action, r):
    n = model.core.n
    if action == "trim":
        assert n > 4
        # The four basis units implement the original coordinates and stay intact.
        c = model.core
        j = 4 + np.argmin(np.linalg.norm(c.C[:, 4:], axis=0))
        keep = np.arange(n) != j
        c.A = c.A[keep]
        c.b = c.b[keep]
        c.B = c.B[keep][:, keep]
        c.C = c.C[:, keep]
    elif action.startswith("add"):
        model.mutate(action, r)
        c = model.core
        extra = c.n - n
        c.A[n:] = r.normal(0, 1.3, (extra, 4))
        c.b[n:] = r.normal(0, 0.6, extra)
        c.B.fill(0)
    elif action != "keep":
        raise ValueError(action)


def output(model, x):
    return model.forward(x[:, None, :])[0][:, 0]


def refit(model, x, y):
    # Exact minimizer for the linear head on all currently stored observations.
    h = np.tanh(x @ model.core.A.T + model.core.b)
    model.core.C = solve(h, y).T.copy()
    # Proxy cost for activation, Gram matrix, targets and factorization.
    n = model.core.n
    return len(x) * (6 * n + n * n) + n**3 // 3 + 2 * n * n


def loss(model, x, y):
    return float(np.mean((output(model, x) - y) ** 2))


class Agent:
    def __init__(self, seed, network, mode="integrated", capacity=32, memory=512):
        if (
            mode not in MODES
            or capacity < (16 if mode == "fixed16" else 4)
            or memory < 24 + BUDGET
        ):
            raise ValueError("invalid mode or resource budget")
        self.network = network
        self.mode = mode
        self.capacity = capacity
        self.memory = memory
        self.r = rng(seed, 111)
        self.model = create(seed)
        if mode == "fixed16":
            for _ in range(4):
                resize(self.model, "add3", self.r)
        self.policy = Policy()
        self.x = np.empty((0, 4))
        self.y = np.empty((0, 2))
        self.round = 0
        self.open = False

    def append(self, x, y):
        self.x = np.vstack([self.x, x])[-self.memory :]
        self.y = np.vstack([self.y, y])[-self.memory :]

    def begin(self, x, y, menu):
        if self.open:
            raise RuntimeError("unclosed block")
        self.open = True
        self.round += 1
        self.cost = 0
        self.menu = menu.copy()
        self.available = np.ones(len(menu), bool)
        self.pending = None
        self.done = False
        self.queries = []
        self.values = []
        self.valid = (x[-6:].copy(), y[-6:].copy())
        self.append(x[:-6], y[:-6])
        self.cost += refit(self.model, self.x, self.y)

    def request(self):
        if not self.open or self.pending is not None:
            raise RuntimeError("unexpected call")
        if self.done or len(self.queries) >= BUDGET:
            return None
        f = features(
            self.x[None],
            self.y[None],
            self.menu[None],
            output(self.model, self.x)[None],
            output(self.model, self.menu)[None],
        )
        v = predict(self.network, f)[0]
        self.cost += (len(self.x) + len(v)) * self.model.edges + len(v) * (9 * 48 + 48)
        j = int(np.where(self.available, v, -np.inf).argmax())
        self.values.append(float(v[j]))
        if v[j] <= PRICE:
            self.done = True
            return None
        self.pending = j
        return j

    def receive(self, j, y):
        if not self.open or not self.available[j] or len(self.queries) >= BUDGET:
            raise RuntimeError("invalid response")
        if self.mode == "integrated" and self.pending != j:
            raise RuntimeError("unrequested observation")
        self.append(self.menu[j], y)
        self.cost += refit(self.model, self.x, self.y)
        self.available[j] = False
        self.pending = None
        self.queries.append(j)

    def close(self):
        if not self.open or self.pending is not None:
            raise RuntimeError("incomplete transaction")
        self.open = False
        m = self.model
        n = m.core.n
        keep = deepcopy(m)
        val = loss(m, *self.valid)
        train = loss(m, self.x, self.y)
        context = np.array(
            [
                1.0,
                min(1.0, 4 * val),
                min(1.0, 4 * train),
                n / self.capacity,
                len(self.x) / self.memory,
                len(self.queries) / BUDGET,
            ]
        )
        allowed = [
            a
            for a, d in (("keep", 0), ("add1", 1), ("add3", 3), ("trim", -1))
            if 4 <= n + d <= self.capacity
        ]
        proposed = "keep"
        if self.mode == "integrated":
            proposed = self.policy.choose(
                context, [ACTIONS.index(a) for a in allowed], self.r
            )[0]
        if self.mode == "scheduled" and self.round % 4 == 0 and "add3" in allowed:
            proposed = "add3"
        if self.mode == "heuristic" and val > 0.035 and "add3" in allowed:
            proposed = "add3"
        trial = deepcopy(m)
        resize(trial, proposed, self.r)
        self.cost += refit(trial, self.x, self.y)
        alt = loss(trial, *self.valid)
        self.cost += (len(self.x) + 6) * m.edges + 6 * trial.edges
        change = (val - alt) / max(val, 1e-8)
        if self.mode == "integrated":
            self.policy.learn(proposed, context, change - 0.002 * (trial.core.n - n))
        accept = proposed != "keep" and (self.mode != "integrated" or change >= 0.02)
        if accept:
            self.model = trial
        self.append(*self.valid)
        self.cost += refit(self.model, self.x, self.y)
        refit(keep, self.x, self.y)  # counterfactual only; never supplied to policy
        assert self.model.core.n <= self.capacity and len(self.x) <= self.memory
        report = dict(
            before=n,
            after=self.model.core.n,
            proposal=ACTIONS.index(proposed),
            accepted=int(accept),
            validation=val,
            alternative=alt,
            queries=len(self.queries),
            memory=len(self.x),
            cost=self.cost,
            params=self.model.params,
            active_links=6 * self.model.core.n,
        )
        return report, keep

    def state(self):
        if self.open:
            raise RuntimeError("checkpoint only between blocks")
        return dict(
            model=self.model.serial(),
            mode=self.mode,
            capacity=self.capacity,
            memory=self.memory,
            x=self.x,
            y=self.y,
            round=self.round,
            prec=self.policy.prec,
            b=self.policy.b,
            rng=self.r.bit_generator.state,
        )

    @classmethod
    def load(cls, state, network):
        obj = cls(0, network, state["mode"], state["capacity"], state["memory"])
        obj.model = Model.load(state["model"])
        obj.x = np.array(state["x"]).reshape(-1, 4).copy()
        obj.y = np.array(state["y"]).reshape(-1, 2).copy()
        obj.round = state["round"]
        obj.policy.prec = np.array(state["prec"]).copy()
        obj.policy.b = np.array(state["b"]).copy()
        obj.r.bit_generator.state = state["rng"]
        return obj
