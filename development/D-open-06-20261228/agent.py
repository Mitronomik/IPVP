"""Online disagreement predictor. No access to roles, truth or time of change."""

import numpy as np


def take(x, q):
    return x[np.arange(len(q))[:, None], q]


def read(panel, q):
    return take(panel[:, 1:], q) != panel[:, :1]


class Memory:
    def __init__(self, archive):
        diff = archive[:, :, 1:] != archive[:, :, :1]
        self.local = diff.transpose(0, 2, 1).copy()
        self.pool = diff.mean(-1)
        self.age = np.zeros(diff.shape[::2], int)

    def inputs(self):
        x = self.local
        drought = np.where(x, np.arange(48, 0, -1), 49).min(2) - 1
        features = [np.log1p(self.age), np.log1p(drought)]
        for k in (4, 12, 48):
            rate = x[:, :, -k:].mean(2)
            features.extend(
                [
                    rate,
                    np.broadcast_to(
                        self.pool[:, -k:].mean(1, keepdims=True), rate.shape
                    ),
                ]
            )
        return np.stack(features, -1)

    def update(self, q, diff):
        i = np.arange(len(q))[:, None]
        self.age += 1
        self.age[i, q] = 0
        self.local[i, q, :-1] = self.local[i, q, 1:]
        self.local[i, q, -1] = diff
        self.pool[:, :-1] = self.pool[:, 1:]
        self.pool[:, -1] = diff.mean(1)


def examples(data, queries):
    mem = Memory(data[:, :48])
    x, y = [], []
    for k, q in enumerate(queries.transpose(1, 0, 2)):
        x.append(take(mem.inputs(), q))
        diff = read(data[:, 48 + k], q)
        y.append(diff)
        mem.update(q, diff)
    return np.vstack(x).reshape(-1, 8), np.ravel(y)


def predict(state, x, delta):
    z = (x - state["mean"]) / state["std"]
    h = np.tanh(z @ state["a"] + state["b"])
    h = np.concatenate([h, np.ones_like(h[:, :, :1])], 2)
    base = np.r_[np.diff(state["c"], axis=1).ravel(), np.diff(state["e"])]
    return h, score(h, base + delta), base


def score(h, w):
    return 1 / (1 + np.exp(-np.einsum("ijk,ik->ij", h, w)))


def adjust(delta, h, p, q, diff):
    residual = diff - take(p, q)
    return 0.995 * delta + 0.03 * (take(h, q) * residual[:, :, None]).mean(1)


def top(p):
    return np.argsort(-p, axis=1, kind="stable")[:, :2]


def periodic(q, age):
    out = q.copy()
    a = age.copy()
    a[np.arange(len(q)), q[:, 0]] = -1
    out[:, 1] = a.argmax(1)
    return out


def pack(q):
    return (5 * q[:, 0] + q[:, 1]).astype(np.uint8)


def unpack(c):
    return np.stack([c // 5, c % 5], axis=-1)


def votes(panel, q):
    selected = np.take_along_axis(panel[:, :, 1:], q, axis=2)
    return selected.sum(-1) + panel[:, :, 0] >= 2
