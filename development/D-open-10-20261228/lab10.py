"""IPVP-D Open 10. Simulated interventions and fresh, held-out commands."""

import sys
from pathlib import Path
import numpy as np

DEV = Path(__file__).resolve().parents[1]
sys.path.append(str(DEV / "D-open-09-20261228"))
from scope09 import mlp as mlp, rng as rng  # noqa: E402
from experiment import orthogonal  # noqa: E402
from engine import Model as Model, Policy as Policy, ACTIONS as ACTIONS  # noqa: E402

SEEDS = (510001, 520001, 530001)
MODES = ("full", "gap", "twin", "double", "transfer", "noisy", "curved")
N = 160
PRICE = 0.01
RIDGE = 0.006
D = 4
BUDGET = 3


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def response(x, w, curved):
    y = x @ w
    if curved:
        # Continuous even and odd components; sustained nonlinear dependence.
        y = y + 0.65 * np.stack(
            [
                np.sin(4 * x[..., 0] + 2 * x[..., 2]),
                np.cos(4 * x[..., 1] - 2 * x[..., 3]),
            ],
            -1,
        )
    return y


def draw(seed, mode, block=0):
    r = rng(seed, 101, block)
    w = rng(seed, 102).normal(0, 0.6, (4, 2))
    basis = orthogonal(r, 4)
    other = orthogonal(r, 4)
    missing = r.permutation(4)
    size = int(r.integers(3))
    omit = dict(
        full=[],
        gap=missing[:1],
        twin=missing[1:2],
        double=missing[:2],
        transfer=missing[:1],
        noisy=[],
        curved=[],
        training=missing[:size],
    )[mode]
    obs = r.normal(size=(24, 4))
    obs[:, omit] = 0
    x = unit(obs) @ basis
    labels = r.permutation(np.repeat(np.arange(4), 3))
    menu = unit(
        (other if mode == "transfer" else basis)[labels] * r.choice([-1, 1], (12, 1))
        + r.normal(0, 0.055, (12, 4))
    )
    noisy = 0.18 if mode == "noisy" else 0.06
    curved = mode == "curved"
    y = response(x, w, curved) + noisy * r.normal(size=(24, 2))
    reveal = response(menu, w, curved) + noisy * r.normal(size=(12, 2))
    test = unit(r.normal(size=(48 if mode == "training" else 128, 4)))
    target = response(test, w, curved)
    if mode == "training":
        target += noisy * r.normal(size=target.shape)
    return dict(
        x=x,
        y=y,
        menu=menu,
        reveal=reveal,
        test=test,
        target=target,
        missing=np.isin(np.arange(4), omit),
        labels=labels,
        law=w,
    )


def batch(seeds, mode):
    samples = [draw(int(s), mode) for s in seeds]
    return {k: np.stack([item[k] for item in samples]) for k in samples[0]}


def take(array, j):
    return array[np.arange(len(array)), j]


def error(y, target):
    return np.mean((y - target) ** 2, axis=(-2, -1))


def hidden(x):
    return np.tanh(0.3 * x)


def solve(h, y):
    # Penalized least squares for the two output heads. Batch or single model.
    ht = h.swapaxes(-1, -2)
    return np.linalg.solve(ht @ h + RIDGE * np.eye(h.shape[-1]), ht @ y)


def fit(x, y):
    return solve(hidden(x), y)


def features(x, y, menu, current, anticipated):
    """No simulator parameters; for each command use only the agent's own history."""
    dots = menu @ x.swapaxes(-2, -1)
    cov = x.swapaxes(-2, -1) @ x
    inv = np.linalg.inv(cov + 0.08 * np.eye(4))
    u = menu @ inv
    leverage = (u * menu).sum(-1)
    sensitivity = (u * u).sum(-1) / (1 + leverage) ** 2
    residual = error(current, y)
    stats = [
        dots.max(-1),
        abs(dots).max(-1),
        (dots * dots).mean(-1),
        leverage / (1 + leverage),
        sensitivity,
        np.linalg.norm(anticipated, axis=-1),
    ]
    for v in [
        residual,
        np.linalg.norm(y, axis=-1).mean(-1),
        np.trace(inv, axis1=-2, axis2=-1),
    ]:
        stats.append(np.broadcast_to(v[:, None], leverage.shape))
    return np.stack(stats, -1)


def predict(s, f):
    norm = (f - s["mu"]) / s["sd"]
    return (np.tanh(norm @ s["a"] + s["b"]) @ s["c"] + s["e"])[..., 0]


def assess(x, y, menu):
    coef = fit(x, y)
    return features(x, y, menu, hidden(x) @ coef, hidden(menu) @ coef), coef


def learn(seed):
    z = batch(range(seed + 1, seed + 4097), "training")
    x, y = z["x"], z["y"]
    actions = rng(seed, 103).random((len(x), 12)).argsort(1)[:, :3]
    records = []
    for j in actions.T:
        opts = take(z["menu"], j)[:, None]
        f, w = assess(x, y, opts)
        before = error(hidden(z["test"]) @ w, z["target"])
        x = np.concatenate([x, opts], axis=1)
        y = np.concatenate([y, take(z["reveal"], j)[:, None]], axis=1)
        after = error(hidden(z["test"]) @ fit(x, y), z["target"])
        records.append((f[:, 0], before, after))
    f, before, after = [np.concatenate(col) for col in zip(*records)]
    mu = f.mean(0)
    sd = np.maximum(0.08, f.std(0))
    net = mlp((f - mu) / sd, (before - after)[:, None], rng(seed, 104), False)
    return dict(
        mu=mu,
        sd=sd,
        **net,
        train_features=f,
        train_before=before,
        train_after=after,
        train_choices=actions.astype(np.uint8)
    )
