"""IPVP-D v0.2. The agent has no access to the simulator, exam or regime."""

import sys
from pathlib import Path
import numpy as np

OLD = Path(__file__).resolve().parents[1] / "D-open-10-20261228"
sys.path.append(str(OLD))
from integrated10 import create, resize, output, refit, Model  # noqa: E402
from lab10 import features, predict, rng, RIDGE  # noqa: E402

ACTIONS = ("stop", "ask", "fit", "grow")
PRICE = np.array([0.0, 0.010, 0.003, 0.018])
FIELDS = (
    "memory_mse",
    "explained",
    "eig_min",
    "eig_max",
    "top_value",
    "mean_value",
    "y_power",
    "forecast_power",
    "bias",
    "quadratic",
    "cubic",
    "width",
    "max_error",
)
KEYS = ("a", "b", "c", "e", "mu", "sd")


def load_net(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in KEYS}


def hidden(m, x):
    return np.tanh(x @ m.core.A.T + m.core.b)


def extend(m, x, y, r):
    # Score the incremental subspace after removing the existing coordinates.
    a = r.normal(0, 1.3, (32, 4))
    b = r.normal(0, 0.6, 32)
    bank = np.tanh(x @ a.T + b)
    h = hidden(m, x)
    bank -= h @ np.linalg.lstsq(h, bank, rcond=1e-10)[0]
    chosen = []
    for _ in range(3):
        q = bank / np.maximum(1e-10, np.linalg.norm(bank, axis=0))
        gain = ((q.T @ y) ** 2).sum(1)
        gain[chosen] = -np.inf
        j = int(gain.argmax())
        chosen.append(j)
        u = q[:, j : j + 1]
        bank -= u @ (u.T @ bank)
    resize(m, "add3", r)
    m.core.A[-3:] = a[chosen]
    m.core.b[-3:] = b[chosen]


def decide(policy, f):
    norm = (f - policy["mu"]) / policy["sd"]
    scores = np.tanh(norm @ policy["a"] + policy["b"]) @ policy["c"] + policy["e"]
    return int(np.argmax(scores)), scores


def heuristic(f):
    if f[2] < 0.25:
        return 1
    if f[0] > 0.02 and f[1] > 0.25:
        return 2
    return 3 if f[0] > 0.09 else 0


class Agent:
    def __init__(self, model, x, y, menu, sampler, policy, seed):
        self.model = model
        self.x, self.y, self.menu = x.copy(), y.copy(), menu.copy()
        self.sampler, self.policy = sampler, policy
        self.r = rng(seed, 112)
        self.available = np.ones(len(menu), bool)
        self.history = []

    @property
    def done(self):
        return len(self.history) >= 3 or bool(self.history and self.history[-1][0] == 0)

    def inspect(self):
        if self.done:
            raise RuntimeError("session finished")
        m, x, y = self.model, self.x, self.y
        p = output(m, x)
        v = predict(
            self.sampler,
            features(
                x[None], y[None], self.menu[None], p[None], output(m, self.menu)[None]
            ),
        )[0]
        j = int(np.argmax(np.where(self.available, v, -np.inf)))
        err = y - p
        power = np.sum(err**2) + 1e-12
        h = hidden(m, x)
        # Fraction of own residual aligned with the current representation.
        q = np.linalg.qr(h, mode="reduced")[0]
        explained = np.sum((q.T @ err) ** 2) / power
        ev = np.linalg.eigvalsh(x.T @ x)
        gram = x @ x.T
        alignment = err @ err.T / power
        f = np.array(
            [
                np.mean(err**2),
                explained,
                ev[0],
                ev[-1],
                v[j],
                np.mean(v[self.available]),
                np.mean(y * y),
                np.mean(p * p),
                np.sum(err.mean(0) ** 2) * len(x) / power,
                np.sum(gram**2 * alignment),
                np.sum(gram**3 * alignment),
                m.core.n,
                np.max(abs(err)),
            ]
        )
        return f, j

    def apply(self, a, j, sensor):
        if self.done or a not in range(4):
            raise ValueError("unavailable action")
        if a == 1:
            if not (0 <= j < len(self.menu) and self.available[j]):
                raise ValueError("invalid query")
            z = self.menu[j : j + 1]
            obs = np.asarray(sensor(j), dtype=float).reshape(1, 2)
            if not np.isfinite(obs).all():
                raise ValueError("invalid observation")
            # Rank-one correction only from the new observation.
            h = hidden(self.model, self.x)
            u = hidden(self.model, z)
            inv = np.linalg.solve(h.T @ h + RIDGE * np.eye(h.shape[1]), u.T)
            k = inv / (1 + (u @ inv).item())
            self.model.core.C += (obs - output(self.model, z)).T @ k.T
            self.x, self.y = np.vstack([self.x, z]), np.vstack([self.y, obs])
            self.available[j] = False
        if a == 3:
            extend(self.model, self.x, self.y, self.r)
        if a in (2, 3):
            refit(self.model, self.x, self.y)
        self.history.append((int(a), int(j) if a == 1 else -1))

    def step(self, sensor):
        f, j = self.inspect()
        a, scores = decide(self.policy, f)
        self.apply(a, j, sensor)
        return a, scores

    def state(self):
        return dict(
            model=self.model.serial(),
            x=self.x.tolist(),
            y=self.y.tolist(),
            menu=self.menu.tolist(),
            available=self.available.tolist(),
            history=[list(row) for row in self.history],
            rng=self.r.bit_generator.state,
        )

    @classmethod
    def restore(cls, s, sampler, policy):
        obj = cls(
            Model.load(s["model"]),
            np.array(s["x"]),
            np.array(s["y"]),
            np.array(s["menu"]),
            sampler,
            policy,
            0,
        )
        obj.r.bit_generator.state = s["rng"]
        obj.available = np.array(s["available"])
        obj.history = list(map(tuple, s["history"]))
        return obj

    @classmethod
    def start(cls, x, y, menu, sampler, policy, seed):
        model = create(seed)
        refit(model, x, y)
        return cls(model, x, y, menu, sampler, policy, seed)
