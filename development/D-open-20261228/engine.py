"""IPVP-D Open 01. Simulator, learner and accountant. No exam API in Agent."""

import sys
from pathlib import Path
from copy import deepcopy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "D-20261228-01"))
from d0 import RNN, concat, split

MODES = ("learned", "fixed3", "fixed12", "scheduled", "heuristic")
T = 6
ACTIONS = (
    "keep",
    "add1",
    "add3",
    "layer",
    "trim",
    "pop",
    "rewire",
    "remember",
    "recent",
    "rate",
)


def rng(*keys):
    return np.random.default_rng(list(keys))


def commands(seed, i, n=24, stream=0):
    r = rng(seed, 10, stream, i)
    return (
        r.uniform(-0.85, 0.85, (n, 2)),
        r.uniform(-0.6, 0.6, (n, 2)),
        r.uniform(-1, 1, (n, 4, T, 2)),
    )


def workshop(seed, k, novel=False):
    """Object j carries an anisotropic response and a material-dependent contact law."""
    items = []
    for j in range(k):
        r = rng(seed, 21, j, int(novel and j == k - 1))
        items.append(
            (
                r.uniform(-0.7, 0.7, 2),
                r.uniform(0.4, 0.9, 2),
                r.choice([-1.0, 1.0], 2),
                r.uniform(1.5, 4.0, 2),
            )
        )
    return items[::-1] if novel else items


def simulate(p, v, u, items=(), switch=False):
    x = []
    y = []
    for a in u.transpose(1, 0, 2):
        x.append(np.hstack([p, a]))
        if switch:
            v = 0.45 * v + 0.75 * a + 0.24 * p[:, ::-1]
            p = np.tanh(
                1.05 * p
                + 0.60 * v
                + 1.1 * (p[:, ::-1] * a)
                + 0.35 * np.sin(4 * p[:, ::-1] + 2 * a)
            )
        else:
            v = 0.58 * v + 0.55 * a
            drive = 0.55 * p + 0.71 * v
            for center, elastic, sign, freq in items:
                offset = drive[:, ::-1] - center
                contact = elastic * np.sin(freq * offset + a[:, ::-1]) * sign
                drive = drive + 0.55 * contact * (0.6 + a * offset / (1 + abs(offset)))
            p = np.tanh(drive)
        y.append(p.copy())
    return np.stack(x, axis=1), np.stack(y, axis=1)


class Model:
    def __init__(self, n, r):
        self.core = RNN.new(n, r)
        self.layers = []
        self.lr = 0.095

    def serial(self):
        return dict(
            core=self.core.serial(),
            lr=self.lr,
            layers=[[w.tolist(), v.tolist()] for w, v in self.layers],
        )

    @classmethod
    def load(cls, state):
        m = cls(1, rng(0))
        m.core = RNN.from_serial(state["core"])
        m.layers = [(np.array(w), np.array(v)) for w, v in state["layers"]]
        m.lr = state["lr"]
        return m

    @property
    def edges(self):
        n = self.core.n
        return n * (n + 6) + sum(w.size + v.size for w, v in self.layers)

    @property
    def params(self):
        return self.edges + self.core.n + 2

    def shape(self):
        return dict(
            n=self.core.n,
            units=self.core.n + sum(w.shape[1] for w, v in self.layers),
            links=self.edges,
            params=self.params,
            depth=1 + len(self.layers),
            modules=1 + len(self.layers),
            kinds=1 + int(bool(self.layers)),
            lr=self.lr,
        )

    def forward(self, x):
        p = self.core.forward(x)[0]
        cache = []
        for w, v in self.layers:
            f = np.concatenate([x, p], axis=2)
            h = np.tanh(f @ w)
            p = p + h @ v
            cache.append((f, h))
        return p, cache

    def loss(self, d):
        return float(np.mean((self.forward(d[0])[0] - d[1]) ** 2))

    def step(self, d):
        if not self.layers:
            return self.core.train(d, self.lr)
        x, y = d
        p, cache = self.forward(x)
        delta = (p - y).reshape(-1, 2)
        for (f, h), (w, v) in zip(cache[::-1], self.layers[::-1]):
            h = h.reshape(-1, w.shape[1])
            dz = (delta @ v.T) * (1 - h * h)
            dv = h.T @ delta
            dw = f.reshape(-1, 6).T @ dz
            delta = delta + dz @ w[-2:].T
            scale = self.lr * 2 / p.size
            w -= scale * dw
            v -= scale * dv
        raw = self.core.forward(x)[0]
        self.core.train((x, raw - delta.reshape(y.shape)), self.lr)
        n = self.core.n
        return len(x) * T * (3 * self.edges + 2 * n * (n + 6))

    def train_cost(self):
        n = self.core.n
        return T * (3 * self.edges + int(bool(self.layers)) * 2 * n * (n + 6))

    def fit(self, d, limit):
        spent = 0
        while (count := min(len(d[0]), (limit - spent) // self.train_cost())) > 0:
            spent += self.step(split(d, 0, count))
        return spent

    def mutate(self, a, r):
        c = self.core
        if a in ("add1", "add3"):
            self.core = c.grow(int(a[-1]), r)
        elif a == "layer":
            self.layers.append((r.normal(0, 0.65, (6, 4)), np.zeros((4, 2))))
        elif a == "trim":
            keep = np.arange(c.n) != np.argmin(np.linalg.norm(c.C, axis=0))
            self.core = RNN(
                c.A[keep], c.B[keep][:, keep], c.C[:, keep], c.b[keep], c.c.copy()
            )
        elif a == "pop":
            self.layers.pop()
        elif a == "rewire":
            j = np.argmin(np.linalg.norm(c.C, axis=0))
            c.A[j] = r.normal(0, 0.5, 4)
            c.B[j] = r.normal(0, 0.2 / np.sqrt(c.n), c.n)
            c.C[:, j] = 0
        elif a == "rate":
            self.lr = 0.045 if self.lr > 0.07 else 0.095


class Memory:
    def __init__(self, cap):
        self.cap = cap
        self.recent = False
        self.data = None
        self.keys = np.empty(0)

    def save(self, d, r):
        pool = concat(self.data, d) if self.data else d
        keys = np.r_[self.keys, r.random(len(d[0]))]
        idx = (np.arange(len(keys)) if self.recent else np.argsort(keys))[-self.cap :]
        idx = np.sort(idx)
        self.keys = keys[idx]
        self.data = tuple(z[idx] for z in pool)

    def sample(self, n, r):
        if self.data is None:
            return None
        idx = r.choice(len(self.keys), min(len(self.keys), n), replace=False)
        return tuple(z[idx] for z in self.data)


class Policy:
    """Online linear contextual bandit. Sherman-Morrison rank-one update."""

    def __init__(self):
        self.prec = np.tile(np.eye(6), (len(ACTIONS), 1, 1))
        self.b = np.zeros((len(ACTIONS), 6))

    def choose(self, x, valid, r):
        proj = self.prec @ x
        mean = (proj * self.b).sum(1)
        scores = mean + 0.08 * np.sqrt(np.maximum(proj @ x, 0.0))
        scores[0] = 0
        j = max(valid, key=lambda j: scores[j] + r.uniform(-1e-8, 1e-8))
        return ACTIONS[j], float(mean[j]), float(scores[j])

    def learn(self, a, x, reward):
        j = ACTIONS.index(a)
        px = self.prec[j] @ x
        self.prec[j] -= np.outer(px, px) / (1 + x @ px)
        self.b[j] += x * np.clip(reward, -1, 1)


class Agent:
    def __init__(self, seed, mode, limit=500000, capacity=512, archive=128):
        self.mode = mode
        self.model = Model(12 if mode == "fixed12" else 3, rng(seed, 31))
        self.limit = limit
        self.capacity = capacity
        self.archive = archive
        self.r = rng(seed, 32)
        self.mem_rng = rng(seed, 33)
        self.mem = Memory(min(16, archive))
        self.val = Memory(32)
        self.policy = Policy() if mode == "learned" else None
        self.ema = None
        self.streak = 0
        self.clock = 0
        self.preference = np.zeros(2)
        self.query = None
        self.used = 0

    def explore(self, p, options):
        # No access to velocity or future sensor readings.
        x = np.concatenate(
            [np.broadcast_to(p[:, None, None, :], options.shape), options], axis=-1
        )
        self.used = x.size // 4 * self.model.edges + 64
        pred = self.model.forward(x.reshape(-1, T, 4))[0].reshape(options.shape)
        spread = ((pred - pred.mean(1, keepdims=True)) ** 2).mean((2, 3))
        self.query = int(
            self.r.random() < 1 / (1 + np.exp(-np.diff(self.preference)[0]))
        )
        return np.argmax(spread, axis=1) if self.query else np.zeros(len(p), dtype=int)

    def state(self):
        def memory(m):
            return dict(
                cap=m.cap,
                recent=m.recent,
                keys=m.keys.tolist(),
                data=[a.tolist() for a in m.data] if m.data else None,
            )

        return dict(
            model=self.model.serial(),
            mode=self.mode,
            clock=self.clock,
            ema=self.ema,
            streak=self.streak,
            mem=memory(self.mem),
            val=memory(self.val),
            policy=(
                [self.policy.prec.tolist(), self.policy.b.tolist()]
                if self.policy
                else None
            ),
            preference=self.preference.tolist(),
            rng=self.r.bit_generator.state,
            mem_rng=self.mem_rng.bit_generator.state,
            limits=[self.limit, self.capacity, self.archive],
        )

    @classmethod
    def restore(cls, s):
        a = cls(0, s["mode"], *s["limits"])
        a.model = Model.load(s["model"])
        a.clock = s["clock"]
        a.ema = s["ema"]
        a.streak = s["streak"]
        for obj, key in [(a.mem, "mem"), (a.val, "val")]:
            m = s[key]
            obj.cap = m["cap"]
            obj.recent = m["recent"]
            obj.keys = np.array(m["keys"])
            if m["data"]:
                obj.data = tuple(np.array(z) for z in m["data"])
        if a.policy:
            a.policy.prec, a.policy.b = map(np.array, s["policy"])
        a.preference = np.array(s["preference"])
        a.r.bit_generator.state = s["rng"]
        a.mem_rng.bit_generator.state = s["mem_rng"]
        return a

    def observe(self, train, val):
        m = self.model
        before = m.params
        query_cost = self.used
        ctrl = 2048 if self.policy else 0
        self.used += ctrl + T * len(val[0]) * m.edges
        loss = m.loss(val)
        avg = loss if self.ema is None else self.ema
        self.ema = 0.75 * avg + 0.25 * loss
        self.streak = self.streak + 1 if loss > 0.02 else 0
        x = np.array(
            [
                1.0,
                min(1.0, loss * 5),
                np.clip(loss / (avg + 1e-9) - 1, -1, 1),
                m.params / self.capacity,
                len(self.mem.keys) / self.archive,
                min(1.0, len(train[0]) / 16),
            ]
        )
        a = "keep"
        value = ucb = None
        if self.policy:
            valid = [
                j
                for j, s in enumerate(ACTIONS)
                if not (
                    (s == "trim" and m.core.n == 1)
                    or (s == "pop" and not m.layers)
                    or (s == "remember" and self.mem.cap >= self.archive)
                    or (s == "recent" and self.mem.cap <= 4)
                    or (s == "layer" and m.params + 32 > self.capacity)
                    or (
                        s.startswith("add")
                        and (m.core.n + int(s[-1])) ** 2
                        + 7 * (m.core.n + int(s[-1]))
                        + 2
                        + 32 * len(m.layers)
                        > self.capacity
                    )
                )
            ]
            a, value, ucb = self.policy.choose(x, valid, self.r)
        if self.mode == "scheduled" and self.clock in (4, 9, 14):
            a = "add3"
        if self.mode == "heuristic" and self.streak >= 2:
            a = "add3"
            self.streak = 0
        old = self.val.sample(8, self.mem_rng) or val
        replay = self.mem.sample(8, self.mem_rng)
        batch = concat(train, replay) if replay else train
        challenger = None
        accepted = False
        reward = None
        selection = 0
        score0 = score1 = None
        shadow = None
        if a != "keep":
            candidate = deepcopy(m)
            candidate.mutate(a, self.r)
            if candidate.params <= self.capacity:
                challenger = candidate
        if challenger is not None:
            cm = deepcopy(self.mem)
            if a == "remember":
                cm.cap = min(cm.cap * 2, self.archive)
                cm.recent = False
            if a == "recent":
                cm.cap = max(4, cm.cap // 2)
                cm.recent = True
            alt = batch
            if a in ("remember", "recent") and self.mem.data:
                n = min(len(cm.keys), cm.cap, 16 if a == "remember" else 4)
                past = split(cm.data, -n) if a == "recent" else cm.sample(n, self.r)
                alt = concat(train, past)
            checks = (len(val[0]) + len(old[0])) * T * (m.edges + challenger.edges)
            part = (self.limit - self.used - checks) // 2
            assert part >= max(m.train_cost(), challenger.train_cost())
            c0 = m.fit(batch, part)
            c1 = challenger.fit(alt, part)
            self.used += c0 + c1 + checks
            score0 = 0.75 * m.loss(val) + 0.25 * m.loss(old)
            score1 = 0.75 * challenger.loss(val) + 0.25 * challenger.loss(old)
            reward = (score0 - score1) / max(1e-12, score0)
            accepted = bool(reward >= 0.02 or self.mode == "scheduled")
            selection = checks + (c0 if accepted else c1)
            if accepted:
                shadow = m
                self.model = challenger
                self.mem = cm
                batch = alt
        elif a != "keep":
            reward = -1.0
        if self.policy and a != "keep":
            self.policy.learn(a, x, reward)
        if self.query is not None:
            self.preference[self.query] += 0.5 * np.clip(
                (avg - loss) / (avg + 1e-9), -1, 1
            )
        # Keep the paired models at their matched checkpoint for external audit.
        pair = (deepcopy(self.model), shadow) if accepted else None
        self.used += self.model.fit(batch, self.limit - self.used)
        self.mem.save(train, self.mem_rng)
        self.val.save(val, self.mem_rng)
        assert 0 < self.used <= self.limit and self.model.params <= self.capacity
        out = dict(
            block=self.clock,
            **self.model.shape(),
            action=a,
            accepted=accepted,
            delta=self.model.params - before,
            proposal_params=challenger.params if challenger else None,
            error=loss,
            baseline=score0,
            candidate=score1,
            reward=reward,
            value=value,
            ucb=ucb,
            replay=len(self.mem.keys),
            mem_cap=self.mem.cap,
            recent=self.mem.recent,
            query=self.query,
            query_cost=query_cost,
            policy_cost=ctrl,
            policy_weights=self.policy.b.size if self.policy else 0,
            selection=selection,
            mac=self.used,
        )
        self.used = 0
        self.query = None
        self.clock += 1
        return out, pair
