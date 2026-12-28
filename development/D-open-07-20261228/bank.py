"""IPVP-D four-input controller, fast evidence weights, variable occupancy."""

import sys
import numpy as np
from streams import DEV

sys.path.append(str(DEV / "D-20261228-01"))
from d0 import RNN

K = 4
CONF = np.array([0.0, 0.68, 0.84, 0.88, 0.88])
VALUE = np.r_[-CONF[:0:-1], CONF]


def flatten(model):
    # A single-step D0 call has h0=0. Recurrent weights have no effect.
    return np.concatenate([p.ravel() for p in (model.A, model.C, model.b, model.c)])


def network(w):
    return RNN(
        w[:16].reshape(4, 4), np.zeros((4, 4)), w[16:24].reshape(2, 4), w[24:28], w[28:]
    )


def scores(x, w):
    if w.ndim == 1:
        out, _ = network(w).forward(x.reshape(-1, 1, 4))
        return (out[:, 0, 0] - out[:, 0, 1]).reshape(x.shape[:-1])
    # Parallel equivalent of the same single-step D0 calls during population search.
    xx = x.reshape(len(w), -1, 4)
    h = np.tanh(xx @ w[:, :16].reshape(-1, 4, 4).transpose(0, 2, 1) + w[:, None, 24:28])
    out = h @ w[:, 16:24].reshape(-1, 2, 4).transpose(0, 2, 1) + w[:, None, 28:]
    return (out[:, :, 0] - out[:, :, 1]).reshape(x.shape[:-1])


class Bank:
    def __init__(self, n, capacity=K):
        self.idx = np.arange(n)
        self.tables = np.zeros((n, capacity, 16), np.int8)
        self.last = np.full((n, capacity), -1, int)
        self.active = np.full(n, -1, int)
        self.cols = np.arange(capacity)

    def erase_dormant(self, rows):
        mask = rows[:, None] & (self.cols != self.active[:, None])
        self.tables[mask] = 0
        self.last[mask] = -1

    def choose(self, w, h6, h16, h12):
        signs = np.sign(self.tables)
        x = np.stack(
            [
                np.einsum("ijk,ik->ij", signs, h6) / 6,
                np.einsum("ijk,ik->ij", signs, h16) / 16,
                np.count_nonzero(signs, axis=2) / 16,
                self.cols == self.active[:, None],
            ],
            axis=-1,
        )
        s = scores(x, w)
        s[self.last < 0] = -np.inf
        pick = s.argmax(1)
        create = s[self.idx, pick] < 0
        pick[create] = self.last[create].argmin(1)
        self.tables[create, pick[create]] = np.clip(h12[create], -4, 4)
        self.active = pick
        return (pick + K * create).astype(np.uint8)

    def predict(self, x):
        return self.tables[self.idx, self.active, x]

    def observe(self, x, y, t):
        i = self.idx, self.active
        self.last[i] = t
        self.tables[*i, x] = np.clip(self.tables[*i, x] + y, -4, 4)


def rollout(w, data, mode="bank", cut=None):
    x, y, a, b, c, d = data
    steps, n = x.shape
    mem = Bank(n, 1 if mode == "one" else K)
    loss = np.zeros(n)
    record = cut is not None
    if record:
        snapshot = np.zeros((n, K, 16), np.int8)
        valid = np.zeros((n, K), bool)
        actions = np.zeros((steps, n), np.uint8)
        preds = np.zeros((steps, n), np.int8)
    for t in range(steps):
        if record:
            rows = cut == t
            if rows.any():
                if mode == "erase":
                    mem.erase_dormant(rows)
                k = mem.tables.shape[1]
                snapshot[rows, :k] = mem.tables[rows]
                valid[rows, :k] = mem.last[rows] >= 0
        if mode == "window":
            choice = np.zeros(n, np.uint8)
            val = np.clip(d[t, mem.idx, x[t]], -4, 4)
        else:
            choice = mem.choose(w, a[t], b[t], c[t])
            val = mem.predict(x[t])
            mem.observe(x[t], y[t], t)
        loss += ((VALUE[val + 4] - y[t]) * 0.5) ** 2
        if record:
            preds[t] = val
            actions[t] = choice
    if record:
        # Empty padding after each 96-step continuation does not enter the analysis.
        pad = np.arange(steps)[:, None] >= cut + 96
        actions[pad] = 255
        preds[pad] = 99
        return actions.T, preds.T, snapshot, valid
    return loss / steps
