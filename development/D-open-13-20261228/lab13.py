"""Paired task generator and Open 13A. Exam targets stay in this evaluator."""

import numpy as np
from agent13 import Graph, signals, remember, mse, PRICE, KEYS, rng
from lab10 import unit, orthogonal, mlp

SEEDS = (810001, 820001, 830001)
MODES = ("noise", "periodic", "interaction", "composed", "novel")
PAIRS = ("same", "place", "material", "both", "broken")
RULES = ("learned", "blind", "ban", "repeat", "material", "shuffled", "swap")


def data(seed, family, side, n, clean=False):
    r = rng(seed, 131, side)
    x = unit(r.normal(size=(n, 4)))
    w = r.normal(0, 0.6, (4, 2))
    basis = orthogonal(r, 4)
    z = x @ basis
    signs = r.choice([-1.0, 1.0], size=2)
    a = 0.66 * np.sin(4.5 * z[:, :2])
    b = 2.2 * z[:, :2] * z[:, 2:]
    y = x @ w
    if family == 1:
        y += signs * a
    if family == 2:
        y += signs * b
    if family == 3:
        y += signs * (a + b)
    if family == 4:
        y += signs * np.tanh(6 * z[:, :2] * np.sin(4 * z[:, 2:]))
    if not clean:
        y += r.normal(size=y.shape) * (0.46 if family == 0 else 0.06)
    return x, y


def descriptors(s):
    r = rng(s, 132)
    return r.uniform(-1, 1, 4), r.uniform(-1, 1, 4)


def source(s, family, kind):
    x, y = data(s, family, 0, 96)
    return remember(
        kind, descriptors(s)[0], x[:48], y[:48], x[48:], y[48:], rng(s, 133)
    )


def families(s):
    r = rng(s, 134)
    family = int(r.integers(3))
    return (
        family,
        int(r.integers(3)),
        int((family + r.integers(1, 3)) % 3),
        int(r.integers(2, 4)),
    )


def episode(s, train):
    from agent13 import signature

    family, new, broken, kind = families(s)
    memory = source(s, family, kind)
    d0, d1 = descriptors(s)
    ds = (d0, np.r_[d0[:2], d1[2:]], np.r_[d1[:2], d0[2:]], d1, d0)
    cases = [int(rng(s, 135).integers(4))] if train else range(5)
    cache = {}
    rows = []
    for i in cases:
        target = (family, family, new, new, broken)[i]
        if target not in cache:
            n = 112 if train else 176
            x, y = data(s, target, 1, n)
            if not train:
                y[48:] = data(s, target, 1, n, clean=True)[1][48:]
            m = Graph().fit(x[:48], y[:48])
            b, _ = m.branch(kind, x[:48], y[:48], rng(s, 136))
            err = [mse(g, x[48:], y[48:]) for g in (m, b)]
            cache[target] = signature(m, x[:48], y[:48]), err
        sig, err = cache[target]
        rows.append((signals(memory, ds[i], sig), err, i, target, ds[i]))
    return rows, (memory["gap"], family, kind, d0)


def gather(seed, train):
    start, n = (1, 1200) if train else (4000, 256)
    items = [episode(seed + i, train) for i in range(start, start + n)]
    r, h = zip(*items)
    cols = [np.array([[v[j] for v in group] for group in r]) for j in range(5)]
    return dict(zip(("f", "err", "case", "target", "desc"), cols)) | dict(
        zip(("gap", "family", "kind", "src"), map(np.array, zip(*h)))
    )


def fit(seed):
    a = gather(seed, True)
    y = (a["err"][:, 0, 1] + PRICE < a["err"][:, 0, 0]).astype(int)
    for name, width in (("full_", 17), ("blind_", 6)):
        x = a["f"][:, 0, :width]
        mu = x.mean(0)
        sd = np.maximum(0.015, x.std(0))
        net = mlp((x - mu) / sd, np.eye(2)[y], rng(seed, 137), True)
        a.update({name + k: v for k, v in dict(mu=mu, sd=sd, **net).items()})
    return a


def gate(data, prefix="full_"):
    return {k: data[prefix + k] for k in KEYS}


def run_a(seed, training):
    z = gather(seed, False)
    f = z["f"]
    neg = z["gap"] > 0
    perm = np.arange(len(f))
    for k in (2, 3):
        for sign in (True, False):
            group = np.where((z["kind"] == k) & (neg == sign))[0]
            perm[group] = np.roll(group, 1)
    shuffled = f.copy()
    shuffled[:, :, 6:13] = f[perm, :, 6:13]
    shuffled[:, :, 13:] = abs(z["desc"] - z["src"][perm, None])
    swap = f.copy()
    swap[:, :, 13:15] = np.where(
        (f[:, :, 13:15] == 0).all(-1, keepdims=True), f[:, 2:3, 13:15], 0.0
    )

    def score(x, prefix="full_"):
        net = gate(training, prefix)
        return (
            np.tanh((x - net["mu"]) / net["sd"] @ net["a"] + net["b"]) @ net["c"]
            + net["e"]
        )

    logits = np.stack(
        [score(f), score(f[:, :, :6], "blind_"), score(shuffled), score(swap)], 2
    )
    a, b, c, d = logits.argmax(-1).transpose(2, 0, 1)
    banned = np.broadcast_to(neg[:, None], a.shape)
    choices = np.stack(
        [
            a,
            b,
            ~banned,
            np.ones_like(a),
            ~(banned & (f[:, :, 13:15] == 0).all(-1)),
            c,
            d,
        ],
        2,
    )
    return dict(**z, choices=choices.astype(np.uint8), logits=logits, perm=perm)
