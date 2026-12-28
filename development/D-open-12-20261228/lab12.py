"""IPVP-D 12A. Paired fork design and an evaluator separated from the agent."""

from copy import deepcopy
import numpy as np
from agent12 import Probe, compare, refit, KEYS
from world11 import setup, rng, mlp, orthogonal, unit, response, loss

SEEDS = (710001, 720001, 730001)
MODES = ("stable", "noise", "curved", "mixed", "novel", "mixed_novel", "biased")
CONTROLS = (
    "restore",
    "keep",
    "repair",
    "learned",
    "min_validation",
    "no_repair",
    "forget",
)


def stream(seed, mode, block, n=16, clean=False, old=False):
    """Same law as Open 11, disjoint commands and noise."""
    common = rng(seed, 113)
    w = common.normal(0, 0.6, (4, 2))
    basis = orthogonal(common, 4)
    r = rng(seed, 121, block)
    z = r.normal(size=(n, 4))
    if (mode == "biased" and block == 0) or (
        old and mode in ("mixed", "mixed_novel", "biased")
    ):
        z[:, 0] = 0
    x = unit(z) @ basis
    y = response(x, w, mode in ("curved", "mixed", "biased"))
    if mode in ("novel", "mixed_novel"):
        y += 0.8 * np.stack(
            [np.sin(5 * x[:, 1] * x[:, 3]), np.tanh(5 * (x[:, 0] ** 2 - x[:, 2] ** 2))],
            1,
        )
    if not clean:
        y += r.normal(0, 0.25 if mode == "noise" else 0.06, (n, 2))
    return x, y


def episode(seed, mode):
    a, _, exam = setup(seed, "mixed" if mode == "biased" else mode, None)
    refit(a.model, a.x, a.y)
    return a, Probe(a), stream(seed, mode, 0), exam


def losses(models, data):
    return np.array([loss(m, *data) for m in models])


def pack(m):
    return np.column_stack((m.core.A, m.core.b, m.core.C.T))


def add(models, x, y):
    for m in models:
        refit(m, x, y)


def train(seed):
    modes = rng(seed, 122).integers(4, size=1200)
    rows = []
    for i, k in enumerate(modes):
        s = seed + 1 + i
        mode = MODES[k]
        a, p, (u, v), _ = episode(s, mode)
        future = stream(s, mode, 2, 64)
        f, _ = compare(p.models, a.x, a.y, u, v)
        before = losses(p.models, future)
        add(p.models, np.vstack([a.x, u]), np.vstack([a.y, v]))
        after = losses(p.models, future)
        rows.append((f, before, after))
    f, before, after = map(np.stack, zip(*rows))
    mu = f.mean(0)
    sd = np.maximum(f.std(0), 0.02)
    data = dict(modes=modes, features=f, before=before, after=after)
    for i, (name, labels, size) in enumerate(
        [("detect_", before[:, 1] > before[:, 0], 2), ("choose_", after.argmin(1), 3)]
    ):
        net = mlp(
            (f - mu) / sd, np.eye(size)[labels.astype(int)], rng(seed, 123, i), True
        )
        data.update({name + k: v for k, v in dict(mu=mu, sd=sd, **net).items()})
    return data


def policies(data):
    return [{k: data[name + k] for k in KEYS} for name in ("detect_", "choose_")]


def trial(seed, mode, nets):
    a, p, (u, v), exam = episode(seed, mode)
    before = losses(p.models, exam)
    p.evaluate(a, u, v, nets)
    sel = np.array([0, 1, 2, p.choice, p.val.argmin(), p.val[:2].argmin(), 3])
    x, y = np.vstack([a.x, u]), np.vstack([a.y, v])
    p.commit(a, u, v, p.choice)
    np.testing.assert_array_equal(x, a.x)
    np.testing.assert_array_equal(y, a.y)
    add(p.models, x, y)
    np.testing.assert_array_equal(pack(a.model), pack(p.models[p.choice]))
    models = p.models + [deepcopy(p.saved)]
    after = losses(models, exam)[sel]
    past = losses(models, stream(seed, mode, 3, 128, clean=True, old=True))[sel]
    weights = np.full((7, 7), np.nan)
    weights[: a.model.core.n] = pack(a.model)
    u2, v2 = stream(seed, mode, 1)
    add(models[:3], np.vstack([x, u2]), np.vstack([y, v2]))
    refit(models[3], np.vstack([x[:-16], u2]), np.vstack([y[:-16], v2]))
    late = losses(models, exam)[sel]
    return dict(
        before=before,
        val=p.val,
        detect=p.detect,
        choice=p.choice,
        logits=np.r_[p.binary, p.scores],
        after=after,
        late=late,
        past=past,
        weights=weights,
        curve=p.trace,
    )


def stack(rows):
    return {k: np.stack([item[k] for item in rows]) for k in rows[0]}


def run_a(seed, nets):
    return stack(
        [
            stack([trial(s, m, nets) for m in MODES])
            for s in range(seed + 4000, seed + 4096)
        ]
    )
