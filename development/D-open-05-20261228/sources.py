"""IPVP-D Open 05. Hidden source families. Column 0 is the initial reading."""

import numpy as np


def rng(*keys):
    return np.random.default_rng(list(keys))


def sample(r, n, p, q, mode):
    # 0,1,2 share a cause. 3 and 4 are independent. 5 depends on the panel.
    p = np.broadcast_to(p, (n,))
    q = np.broadcast_to(q, (n,))
    errors = r.random((n, 6)) < np.column_stack([p, p, p, q, q, q])
    errors[:, 1:3] = errors[:, 0:1]
    errors[:, 5] = r.random(n) < 0.5
    if mode == "T":
        for col, parent in [(1, 0), (2, 0), (5, 3)]:
            inherit = r.random(n) < 0.85
            errors[:, col] = np.where(inherit, errors[:, parent], r.random(n) < 0.2)
    if mode == "U":
        errors[:] = errors[:, 0:1]
    return errors


def matched(r, n):
    e = np.empty((n, 6), bool)
    for j in [0, 3, 4, 5]:
        e[:, j] = r.permutation(n) < n // (2 if j == 5 else 6)
    e[:, 1:3] = e[:, 0:1]
    return e


def layout(r, mode):
    order = np.r_[0, r.permutation(np.arange(1, 6))]
    lineage = np.array([0, 0, 0, 1, 2, 1 if mode == "T" else -1])
    if mode == "U":
        lineage[:] = 0
    return order, lineage[order]


def encode(errors, truth):
    # Actual reports rather than simulator error flags.
    return (errors ^ truth[:, None]).astype(np.uint8)


def train_set(seed):
    r = rng(seed)
    hist = []
    endpoints = []
    current = []
    for _ in range(6000):
        mode = r.choice(["normal", "drift", "U"], p=[0.65, 0.27, 0.08])
        p = r.uniform(0.045, 0.32)
        q = p if r.random() < 0.65 else r.uniform(0.06, 0.29)
        if mode == "drift":
            levels = [r.uniform(0.035, 0.12), r.uniform(0.34, 0.48)]
            if r.random() < 0.5:
                levels.reverse()
            p = np.full(49, levels[0])
            p[-r.integers(1, 34) :] = levels[1]
        elif mode == "U":
            p = 0.5
        order, _ = layout(r, mode)
        e = sample(r, 49, p, q, mode)[:, order]
        y = r.integers(0, 2, 49, dtype=np.uint8)
        reports = encode(e, y)
        hist.append(reports[:48])
        current.append(reports[-1])
        endpoints.append(y)
    return np.stack(hist), np.stack(current), np.stack(endpoints)


def panel(seed, mode):
    r = rng(seed)
    order, family = layout(r, mode)
    if mode == "E":
        hist = np.vstack([matched(r, 36), matched(r, 12)])
        now = sample(r, 32, 1 / 6, 1 / 6, mode)
    elif mode == "T":
        hist = sample(r, 48, 0.2, 0.2, mode)
        now = sample(r, 32, 0.2, 0.2, mode)
    elif mode == "U":
        hist = sample(r, 48, 0.5, 0.5, mode)
        now = sample(r, 32, 0.5, 0.5, mode)
    elif mode == "D":
        hist = sample(r, 48, 0.05, 0.15, mode)
        now = sample(r, 49, np.r_[np.full(24, 0.42), np.full(25, 0.05)], 0.15, mode)
    else:
        raise ValueError(mode)
    truth = r.integers(0, 2, 48 + len(now), dtype=np.uint8)
    reports = encode(np.vstack([hist, now])[:, order], truth)
    if mode == "U":
        reports[49::2] = reports[48::2]
        truth[49::2] = 1 - truth[48::2]
    # E counterfactual: interchange the two copies with two independent channels.
    twin = np.argsort(order)[np.array([0, 3, 4, 1, 2, 5])[order]]
    return reports, truth, family, twin


def test_set(seed, mode):
    raw = [panel(s, mode) for s in range(seed, seed + 64)]
    return dict(zip(["reports", "truth", "family", "twin"], map(np.stack, zip(*raw))))


def unpack(data, mode, frozen=False):
    r, t = data["reports"], data["truth"]
    old = []
    past = []
    for j in range(r.shape[1] - 48):
        start = j if mode == "D" and not frozen else 0
        old.append(r[:, start : start + 48])
        past.append(t[:, start : start + 48])
    return (
        np.stack(old, 1).reshape(-1, 48, 6),
        np.stack(past, 1).reshape(-1, 48),
        r[:, 48:].reshape(-1, 6),
        t[:, 48:].ravel(),
    )
