"""IPVP-D 0.6. An input/output stream is the only observation interface."""

import sys
from pathlib import Path
from collections import deque
import numpy as np

PREV = Path(__file__).resolve().parents[1] / "D-open-14-20261228"
sys.path.append(str(PREV))
from agent14 import BASE, solve, loss, rng as rng  # noqa: E402
from agent13 import decide, KEYS as KEYS  # noqa: E402
from lab10 import mlp as mlp  # noqa: E402

POLICIES = ("learned", "no_archive", "base", "small", "large", "scheduled", "heuristic")
STATIC = {"base": 0, "small": 4, "large": 16}
RATE = 40000
SPACE = 12000
WINDOW = 128


def waves(x, keys):
    indices = np.asarray(keys, dtype=int)
    theta = np.pi * x[:, indices % 2] * (1 + indices // 2)
    return np.stack((np.sin(theta), np.cos(theta)), axis=-1).reshape(len(x), -1)


def design(x, keys):
    h = BASE.features(x)
    return np.column_stack([h, waves(x, keys)]) if keys else h


def fit(x, y, keys):
    return solve(design(x, keys), y)


def predict(x, keys, c):
    return design(x, keys) @ c


def size(keys):
    return 4 + 2 * len(keys)


def fit_cost(n, p):
    return n * (p * p + 10 * p) + p**3 // 3 + 2 * p * p


def forward_cost(n, p):
    return n * 10 * p


def shortlist(x, y, keys, limit):
    """Choose one extra frequency by joint residual correlation and one weak pair."""
    k = len(keys)
    h = design(x, keys)
    w = solve(h, y)
    residual = y - h @ w
    options = [j for j in range(limit) if j not in keys]
    z = waves(x, options)
    power = ((z.T @ residual) ** 2).sum(1).reshape(-1, 2).sum(1)
    j = options[int(np.argmax(power))]
    choices = [keys, keys + (j,)]
    if k:
        drop = int(np.argmin(np.sum(w[4:].reshape(k, 4) ** 2, axis=1)))
        choices.append(keys[:drop] + keys[drop + 1 :])
    return choices


def proposals(x, y, keys, limit):
    n = len(x)
    cut = n - max(8, n // 4)
    a, b = x[:cut], y[:cut]
    opts = shortlist(a, b, keys, limit)
    train = []
    val = []
    for op in opts:
        w = fit(a, b, op)
        train.append(loss(predict(a, op, w), b))
        val.append(loss(predict(x[cut:], op, w), y[cut:]))
    if len(opts) == 2:
        train.append(train[0])
        val.append(val[0])
    f = np.r_[
        np.log(np.array(train + val) + 1e-6),
        np.log((val[1] + 1e-6) / (val[0] + 1e-6)),
        np.log((val[2] + 1e-6) / (val[0] + 1e-6)),
        len(keys) / cut,
        1 / np.sqrt(cut),
        float(bool(keys)),
    ]
    return opts, f, np.asarray(val[: len(opts)])


def search_cost(n, p, limit):
    cut = n - max(8, n // 4)
    sizes = [p, p + 2] + ([p - 2] if p > 4 else [])
    return (
        fit_cost(cut, p)
        + forward_cost(cut, p)
        + 20 * cut * limit
        + sum(fit_cost(cut, j) + forward_cost(n, j) for j in sizes)
    )


def model_size(keys):
    return len(keys) + 2 * size(keys) + 1


class Stream:
    def __init__(self, policy, net=None, rate=RATE, space=SPACE):
        if policy not in POLICIES:
            raise ValueError(policy)
        self.policy = policy
        self.net = net if policy in ("learned", "no_archive") else None
        self.keys = tuple(range(STATIC.get(policy, 0)))
        self.c = np.zeros((size(self.keys), 2))
        self.archive = []
        self.buf = deque(maxlen=WINDOW)
        self.errors = deque(maxlen=32)
        self.t = self.used = self.skipped = self.age = self.since = 0
        self.rate, self.space = rate, space
        self.active = False
        self.anchor = 0
        self.next_id = 0
        self.peak = self.storage()
        if self.peak > space or rate < forward_cost(1, size(self.keys)):
            raise ValueError("insufficient starting budget")

    def storage(self):
        return (
            (24 + sum(v.size for v in self.net.values()) if self.net else 24)
            + 6 * len(self.buf)
            + len(self.errors)
            + model_size(self.keys)
            + sum(model_size(k) for _, k, _ in self.archive)
        )

    def pay(self, cost):
        if self.used + cost > self.t * self.rate:
            self.skipped += 1
            return False
        self.used += cost
        return True

    def remember(self):
        if self.policy == "no_archive" or self.anchor == 0:
            return -1
        self.next_id += 1
        self.archive.append((self.next_id, self.keys, self.c.copy()))
        return self.next_id

    def reserve(self, extra=0):
        while self.archive and self.storage() + extra > self.space:
            self.archive.pop(0)
        return self.storage() + extra <= self.space

    def recall(self, x, y):
        if not self.archive or self.policy == "scheduled":
            return -1
        cost = sum(forward_cost(len(x), size(k)) for _, k, _ in self.archive)
        if not self.pay(cost):
            return -1
        best = float("inf")
        for idx, keys, c in self.archive:
            err = loss(predict(x, keys, c), y)
            if err < best:
                best, match = err, (idx, keys, c)
        if best > 0.025:
            return -1
        idx, keys, c = match
        self.keys, self.c = keys, c.copy()
        self.active = True
        self.since = 0
        self.anchor = self.t
        self.errors.clear()
        return idx

    def update(self, x, y, scheduled):
        n = len(x)
        p = size(self.keys)
        limit = max(16, 2 * ((self.age + 3) // 4), len(self.keys) + 1)
        if self.policy in STATIC:
            if not self.pay(fit_cost(n, p)):
                return 0, None
            self.c = fit(x, y, self.keys)
            self.anchor = self.t
            return 0, None
        if self.policy == "scheduled" and not scheduled:
            if not self.pay(fit_cost(n, p)):
                return 0, None
            self.c = fit(x, y, self.keys)
            self.anchor = self.t
            return 0, None
        price = search_cost(n, p, limit) + fit_cost(n, p + 2)
        if scheduled:
            price = (
                fit_cost(n, p)
                + forward_cost(n, p)
                + 20 * n * limit
                + fit_cost(n, p + 2)
            )
        if self.net:
            price += 48 * (11 + 3)
        if not self.pay(price):
            return 0, None
        if scheduled:
            opts = shortlist(x, y, self.keys, limit)
        else:
            opts, f, val = proposals(x, y, self.keys, limit)
        if scheduled:
            action = 1
        elif self.net:
            _, scores = decide(self.net, f)
            action = int(scores[: len(opts)].argmax())
        else:
            action = int(np.argmin(val + 0.002 * np.array([0, 1, -1])[: len(opts)]))
        if action == 1 and (not self.reserve(5) or forward_cost(1, p + 2) > self.rate):
            self.skipped += 1
            action = 0
        old = self.keys
        self.keys = opts[action]
        self.c = fit(x, y, self.keys)
        self.anchor = self.t
        return action, old if action else None

    def step(self, x, y):
        """Compute prediction, then use the observed response to update the next state."""
        self.t += 1
        if not self.pay(forward_cost(1, size(self.keys))):
            raise RuntimeError("prediction budget")
        pred = predict(x[None], self.keys, self.c)[0]
        self.errors.append(float(np.mean((pred - y) ** 2)))
        self.age += 1
        self.since += 1
        self.buf.append(np.r_[x, y])
        if not self.reserve():
            raise RuntimeError("state budget insufficient")
        alarm = False
        save = recall = -1
        action = 0
        old = None
        anchor = self.anchor
        if self.active and len(self.errors) >= 20:
            e = list(self.errors)
            if sum(e[-6:]) / 6 > max(0.055, 3.5 * sum(e[:-6]) / (len(e) - 6)):
                alarm = True
                save = self.remember()
                self.buf = deque(list(self.buf)[-6:], maxlen=WINDOW)
                self.age = self.since = 6
                self.errors.clear()
                self.active = False
                self.anchor = 0
                if self.policy not in STATIC and self.policy != "scheduled":
                    self.keys = ()
                self.c = np.zeros((size(self.keys), 2))
                self.reserve()
        if not self.active and 6 <= self.age <= 18 and self.archive:
            data = np.array(self.buf)
            recall = self.recall(data[:, :4], data[:, 4:])
        scheduled = self.policy == "scheduled" and self.t % 64 == 0
        ready = not self.active and self.age >= 24
        # A low recent error suppresses both refitting and structural tests.
        pressure = (
            self.since >= 6
            and len(self.errors) >= 6
            and sum(list(self.errors)[-6:]) / 6 > 0.008
        )
        if scheduled or ready or (self.active and pressure and self.age >= 24):
            data = np.array(self.buf)
            action, old = self.update(data[:, :4], data[:, 4:], scheduled)
            self.active = self.anchor > 0
            self.since = 0
            if ready:
                self.errors.clear()
        if not self.reserve():
            raise RuntimeError("overflow")
        self.peak = max(self.peak, self.storage())
        return pred, dict(
            alarm=alarm, save=save, source=anchor, recall=recall, action=action, old=old
        )

    def state(self):
        return dict(
            policy=self.policy,
            keys=list(self.keys),
            c=self.c.tolist(),
            archive=[[j, list(k), v.tolist()] for j, k, v in self.archive],
            buf=[v.tolist() for v in self.buf],
            errors=list(self.errors),
            **{
                k: getattr(self, k)
                for k in (
                    "rate",
                    "space",
                    "t",
                    "used",
                    "skipped",
                    "age",
                    "since",
                    "active",
                    "anchor",
                    "next_id",
                    "peak",
                )
            },
        )

    @classmethod
    def load(cls, state, net):
        obj = cls(state["policy"], net, state["rate"], state["space"])
        obj.keys = tuple(state["keys"])
        obj.c = np.array(state["c"])
        obj.archive = [(j, tuple(k), np.array(v)) for j, k, v in state["archive"]]
        obj.buf = deque(map(np.array, state["buf"]), maxlen=WINDOW)
        obj.errors = deque(state["errors"], maxlen=32)
        for k in (
            "t",
            "used",
            "skipped",
            "age",
            "since",
            "active",
            "anchor",
            "next_id",
            "peak",
        ):
            setattr(obj, k, state[k])
        return obj
