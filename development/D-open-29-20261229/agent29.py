"""IPVP-D 0.20. Learn what old observations can fix and value future offers."""

from pathlib import Path
import sys
import numpy as np

PREV = Path(__file__).resolve().parents[1] / "D-open-28-20261229"
sys.path.append(str(PREV))
from agent28 import (  # noqa: E402,F401
    rng,
    Task,
    world,
    save,
    features,
    routes,
    load,
    predict,
    inputs,
    UNIT,
    BUDGET,
    PRICES,
)
from trials28 import fresh, unrelated, distractor, offers  # noqa: E402,F401
from memory22 import fit_record  # noqa: E402,F401

SEEDS = (2410101, 2420101, 2430101)
JOBS = [s + i for s in SEEDS for i in range(10)]
N = 320
PATHS = ("L", "E", "U", "S", "N")
METHODS = (
    "plan",
    "myopic",
    "pace",
    "free",
    "fit",
    "always",
    "v19",
    "shuffle",
    "frozen",
    "first",
)
D, H = 10, 24


def base(seed):
    a = routes(seed - 100000)[0]
    a.seed = seed
    with np.load(PREV / "raw" / f"life{seed-100000}.npz", allow_pickle=False) as z:
        return a, load(z, "net0_"), int(z["good"])


def evidence(err, seen, gap, trust):
    # No condition, count of informative examples, phase or true sign.
    e0, e1 = err
    scale = 0.001 + gap
    return np.array(
        [
            np.log1p(100 * e0),
            np.log1p(100 * e1),
            (e0 - e1) / (0.005 + e0 + e1),
            np.tanh((e0 - e1) / scale),
            np.log1p(100 * seen),
            np.log1p(100 * gap),
            min(2.0, seen / scale),
            np.sqrt(gap),
            trust,
            trust**2,
        ],
        float,
    )


def update(trust, j, probe, delayed):
    if abs(delayed[0] - delayed[1]) >= 0.005:
        agree = float((probe[1] < probe[0]) == (delayed[1] < delayed[0]))
        trust[j] = 0.75 * trust[j] + 0.25 * agree


def fit(seed, x, y):
    # Two signed, scaled observed gains, trained with full-batch Adam.
    r = rng(seed, 291)
    w = [r.normal(0, 0.22, (D, H)), np.zeros(H), r.normal(0, 0.06, (H, 2)), np.zeros(2)]
    m = [np.zeros_like(p) for p in w]
    v = [np.zeros_like(p) for p in w]
    curve = []
    for epoch in range(1, 181):
        h = np.tanh(x @ w[0] + w[1])
        d = h @ w[2] + w[3] - y
        curve.append((d * d).mean(0))
        d *= 2 / len(x)
        back = (d @ w[2].T) * (1 - h * h)
        for k, g in enumerate((x.T @ back, back.sum(0), h.T @ d, d.sum(0))):
            g = g + 0.0001 * w[k]
            m[k] = 0.9 * m[k] + 0.1 * g
            v[k] = 0.999 * v[k] + 0.001 * g * g
            w[k] -= (
                0.012
                * (m[k] / (1 - 0.9**epoch))
                / (np.sqrt(v[k] / (1 - 0.999**epoch)) + 1e-8)
            )
    return w, np.array(curve)


def estimates(w, x):
    return np.tanh(x @ w[0] + w[1]) @ w[2] + w[3]


def bellman(gains, prices, horizon=N, budget=BUDGET):
    """Empirical expectation of the maximum, conditional on observed offer."""
    V = np.zeros((horizon + 1, budget + 1))
    tails = []
    for p in PRICES:
        a = np.sort(gains[prices == p] - UNIT * p)
        tails.append((p, a, np.r_[np.cumsum(a[::-1])[::-1], 0.0]))
    for h in range(1, horizon + 1):
        v = V[h - 1]
        V[h] = v
        for p, a, sums in tails:
            delta = v[p:] - v[:-p]
            i = np.searchsorted(a, delta, side="right")
            V[h, p:] += (sums[i] - (len(a) - i) * delta) / len(gains)
    return V


class Controller:
    """One bounded session. No access to measurements before payment."""

    def __init__(self, w, V, trust, method="plan"):
        self.w = w
        self.V = V
        self.trust = np.array(trust, float)
        self.method = method
        self.t = 0
        self.left = BUDGET
        self.pending = None

    def choose(self, err, seen, gap, j, p, check, legacy=None):
        if self.pending is not None or self.t >= N:
            raise RuntimeError("feedback pending or horizon reached")
        if j not in (0, 1) or p not in PRICES:
            raise ValueError("invalid offer")
        j, p = int(j), int(p)
        method = self.method
        x = evidence(err, seen, gap, self.trust[j])
        a, b = estimates(self.w, x) * (0.02 + gap)
        rerank = bool(err[1] < err[0])
        free = rerank and a > 0
        value = b + (min(a, 0.0) if rerank else 0.0)
        balance = self.left
        ask = False
        hurdle = 0.0
        if method in ("plan", "shuffle", "frozen"):
            if p <= balance:
                row = self.V[N - self.t - 1]
                hurdle = float(row[balance] - row[balance - p])
        elif method == "pace":
            balance = min(BUDGET, 12 + self.t // 6) - (BUDGET - self.left)
        if method == "v19":
            free = False
            value = float(legacy)
        elif method == "first":
            free = False
        elif method == "fit":
            free = rerank
        if method not in ("free", "fit", "first"):
            ask = bool(
                p <= balance and (method == "always" or value > UNIT * p + hurdle)
            )
        second = free
        probe = None
        if ask:
            self.left -= p
            probe = tuple(check())
            second = probe[1] < probe[0]
        self.pending = (j, probe)
        return int(ask), int(second), self.left, float(a), float(value), hurdle

    def observe(self, loss):
        if self.pending is None:
            raise RuntimeError("choose first")
        j, probe = self.pending
        if probe is not None and self.method != "frozen":
            update(self.trust, j, probe, loss)
        self.t += 1
        self.pending = None
