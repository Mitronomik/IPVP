"""IPVP-D 0.19. Paid validation of one of two proposed forecasts."""

from pathlib import Path
import sys
import numpy as np

PREV = Path(__file__).resolve().parents[1] / "D-open-27-20261229"
sys.path.append(str(PREV))
from agent27 import (  # noqa: E402,F401
    Monitor,
    Player,
    models,
    load,
    known,
    CAP,
    PATHS,
    rng,
    Task,
    world,
    damage,
    save,
)  # noqa: E402,F401
from trials27 import request  # noqa: E402,F401

SEEDS = (2310101, 2320101, 2330101)
JOBS = [s + i for s in SEEDS for i in range(10)]
PRICES = (1, 5, 20)
UNIT = 0.002
BUDGET = 120
MARGIN = 0.005
METHODS = (
    "value",
    "v18",
    "always",
    "blind",
    "shuffle",
    "source",
    "unknown",
    "matched",
    "wait",
    "switch",
    "fit48",
    "reverse",
)
D, H = 22, 24


def routes(seed):
    prior = seed - 100000
    base, _ = models(prior)
    with np.load(PREV / "raw" / f"life{prior}.npz", allow_pickle=False) as z:
        return (
            Monitor(seed, base, net=load(z, "net0_")),
            Player(seed, "wait"),
            Monitor(seed, base, "switch"),
        )


def features(a):
    """Only address state after choose and before receiving any current error."""
    q, i, j = a.pending
    m = a.maps[a.active]
    row = m[q]
    history = a.history
    ev = a.evidence
    options = a.options()
    vote = [a.maps[k][q] for _, k in options]
    p = a.past[-8:]
    return np.array(
        [
            float(row[i] < 0.5),
            float(row[i]),
            float(row[j]),
            np.count_nonzero(row) / 6,
            known(m).mean(),
            len(a.maps) / CAP,
            float(a.active == 0),
            len(history) / 8,
            sum(s < 0 for _, s in history) / 8,
            sum(k == q and s < 0 for k, s in history) / 8,
            sum(k == q for k, *_ in ev) / 8,
            sum(x for *_, x, y in ev) / 8,
            sum(y for *_, x, y in ev) / 8,
            sum(x[0] for x in p) / 8,
            sum(x[1] for x in p) / 8,
            (options[0][0] / 8 if options else 0),
            sum(v[i] >= 0.5 for v in vote) / CAP,
            sum(v[j] >= 0.5 for v in vote) / CAP,
            float(a.context is not None),
            float(a.review is not None),
            float(len(history) > 0 and history[-1][1] < 0),
        ],
        dtype=float,
    )


def inputs(f, channel, only=False):
    return np.concatenate(
        [
            np.zeros_like(f) if only else f,
            (2 * np.asarray(channel, dtype=float) - 1)[..., None],
        ],
        axis=-1,
    )


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -40, 40)))


def predict(net, x):
    h = np.tanh(x @ net[0] + net[1])
    y = h @ net[2] + net[3]
    return np.stack((sigmoid(y[..., 0]), y[..., 1] / 5), axis=-1)


def fit(seed, x, targets):
    """Common full-batch Adam. Logistic risk plus squared error of scaled gain."""
    r = rng(seed, 281)
    net = [
        r.normal(0, 0.22, (D, H)),
        np.zeros(H),
        r.normal(0, 0.09, (H, 2)),
        np.array([-2.0, 0.0]),
    ]
    m = [np.zeros_like(v) for v in net]
    v = [np.zeros_like(w) for w in net]
    curve = []
    for epoch in range(1, 151):
        h = np.tanh(x @ net[0] + net[1])
        z = h @ net[2] + net[3]
        p = sigmoid(z[:, 0])
        diff = z[:, 1] - 5 * targets[:, 1]
        curve.append(
            [
                np.mean(np.logaddexp(0, z[:, 0]) - targets[:, 0] * z[:, 0]),
                np.mean(diff**2),
            ]
        )
        d = np.stack((p - targets[:, 0], 2 * diff), axis=1) / len(x)
        back = (d @ net[2].T) * (1 - h * h)
        for k, g in enumerate((x.T @ back, back.sum(0), h.T @ d, d.sum(0))):
            g = g + 0.0002 * net[k]
            m[k] = 0.9 * m[k] + 0.1 * g
            v[k] = 0.999 * v[k] + 0.001 * g * g
            net[k] -= (
                0.01
                * (m[k] / (1 - 0.9**epoch))
                / (np.sqrt(v[k] / (1 - 0.999**epoch)) + 1e-8)
            )
    return net, np.asarray(curve)


def buy(gain, price, left):
    return bool(price <= left and gain > UNIT * price)


class Policy:
    """The callback sees a request only when the agent actually pays."""

    def __init__(self, net, left=BUDGET):
        self.net = net
        self.left = left

    def choose(self, f, channel, price, check):
        if channel not in (0, 1) or price not in PRICES:
            raise ValueError("invalid offer")
        risk, gain = predict(self.net, inputs(f, channel))
        paid = buy(gain, price, self.left)
        second = False
        if paid:
            self.left -= price
            a, b = check()
            second = b < a
        return int(second), bool(paid), float(risk), float(gain)
