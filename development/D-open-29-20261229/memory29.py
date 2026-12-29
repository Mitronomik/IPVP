"""Public v0.20 API and checkpoints. Only observed losses enter the controller."""

from pathlib import Path
import json
import numpy as np
from agent29 import (
    N,
    BUDGET,
    PRICES,
    Controller,
    base,
    bellman,
    evidence,
    estimates,
    load,
    update,
)
from memory27 import Memory as Router


def rebuild(z, k=0):
    """Recover the empirical offer distribution from paid training logs."""
    x = []
    for i, (o, v) in enumerate(zip(z["trainoffers"], z["traindata"])):
        if i % N == 0:
            trust = np.full(2, 0.5)
        j = o[0]
        x.append(evidence(v[:2], v[2], v[3], trust[j]))
        update(trust, j, v[4:6], v[6:8])
    np.testing.assert_array_equal(trust, z["trust"])
    w = load(z, f"net{k}_")
    d = z["traindata"]
    g = estimates(w, np.array(x)) * (0.02 + d[:, 3, None])
    gain = g[:, 1] + np.where(d[:, 1] < d[:, 0], np.minimum(0.0, g[:, 0]), 0.0)
    price = z["trainoffers"][:, 1]
    return w, gain, price


def candidates(graphs, x, scale, active=None):
    raw = np.stack([g.predict(x) for g in graphs])
    mid = raw.mean(0)
    out = mid + scale * (raw - mid)
    if active is not None:
        out[:, ~np.asarray(active, dtype=bool)] = mid[~np.asarray(active, dtype=bool)]
    return out


class Memory:
    def __init__(self, router, w, gain, price, trust):
        self.router = router
        self.gain = np.asarray(gain)
        self.price = np.asarray(price)
        self.control = Controller(w, bellman(self.gain, self.price), trust)
        self.scale = None

    @classmethod
    def fresh(cls, seed, words):
        with np.load(
            Path(__file__).with_name("raw") / f"life{seed}.npz", allow_pickle=False
        ) as archive:
            z = dict(archive)
        return cls(Router(words, base(seed)[0]), *rebuild(z), z["trust"])

    def select(self, x, y, read, active, archive, scale, channel, price, check):
        if self.control.t >= N or channel not in (0, 1) or price not in PRICES:
            raise ValueError("invalid or expired offer")
        if np.shape(active) != (48,) or np.shape(archive) != (48, 2):
            raise ValueError("expected 48 stored observations")
        _, move = self.router.select(x, y, read)
        graphs = self.router.pending[0]
        self.scale = scale
        old = candidates(graphs, x, scale, active)
        err = ((old - archive) ** 2).mean((1, 2))
        seen = np.mean((old[0] - old[1]) ** 2)
        gap = np.mean((scale * (graphs[0].predict(x) - graphs[1].predict(x))) ** 2)

        def forecasts(z):
            return candidates(graphs, z, scale)

        paid, index, left, reuse, gain, hurdle = self.control.choose(
            err, seen, gap, channel, price, lambda: check(forecasts)
        )
        return lambda z: forecasts(z)[index], dict(
            move=move,
            paid=paid,
            second=index,
            left=left,
            reuse=reuse,
            gain=gain,
            hurdle=hurdle,
        )

    def observe(self, x, y, transfer):
        if self.control.pending is None:
            raise RuntimeError("select first")
        if (
            np.shape(transfer) != (16, 2)
            or np.shape(x) != (16, 4)
            or np.shape(y) != (16, 2)
        ):
            raise ValueError("expected 16 fresh observations")
        pair = candidates(self.router.pending[0], x, self.scale)
        loss = ((pair - transfer) ** 2).mean((1, 2))
        self.router.observe(x, y)
        self.control.observe(loss)
        return loss

    def state(self):
        c = self.control
        if c.pending is not None:
            raise RuntimeError("feedback pending")
        return dict(
            router=self.router.state(),
            weights=[v.tolist() for v in c.w],
            gain=self.gain.tolist(),
            price=self.price.tolist(),
            left=int(c.left),
            t=int(c.t),
            trust=c.trust.tolist(),
        )

    @classmethod
    def load(cls, state):
        m = cls(
            Router.load(state["router"]),
            [np.asarray(v) for v in state["weights"]],
            state["gain"],
            state["price"],
            state["trust"],
        )
        if not (
            0 <= state["left"] <= BUDGET
            and 0 <= state["t"] <= N
            and state["t"] == m.router.agent.t
        ):
            raise ValueError("invalid checkpoint")
        m.control.left = state["left"]
        m.control.t = state["t"]
        return m

    @classmethod
    def saved(cls):
        return cls.load(
            json.loads(Path(__file__).with_name("session.json").read_text())
        )
