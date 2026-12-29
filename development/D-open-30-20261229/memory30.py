"""Public continuous observation API for Open 30."""

import json
from pathlib import Path
import numpy as np
from agent30 import (
    N,
    PRICES,
    BUDGET,
    Strategy,
    backbone,
    load,
    logit,
    bellman,
    describe,
)
from memory27 import Memory as Router


class Memory:
    def __init__(self, router, w, q, gain, price):
        self.router = router
        self.gain = np.asarray(gain)
        self.price = np.asarray(price)
        self.policy = Strategy("online", (w, q, bellman(self.gain, self.price)), 0.0)

    @classmethod
    def fresh(cls, seed, words):
        with np.load(
            Path(__file__).with_name("raw") / f"life{seed}.npz", allow_pickle=False
        ) as z:
            return cls(
                Router(words, backbone(seed)[0]),
                load(z, "net0_"),
                logit(z["q0"]),
                z["gains0"],
                z["tprice"],
            )

    def select(self, x, y, read, reports, price, check):
        if self.policy.t >= N or price not in PRICES:
            raise ValueError("invalid or expired offer")
        rows = np.array(reports)
        if (
            rows.ndim != 2
            or rows.shape[1] != 3
            or set(rows[:, 0]) != {0, 1}
            or rows[:, 0].sum() * 2 == len(rows)
        ):
            raise ValueError(
                "expected binary reports with two origins and a strict majority"
            )
        desc = describe(rows)
        _, move = self.router.select(x, y, read)
        first, second = self.router.pending[0]
        gap = float(np.mean((first.predict(x) - second.predict(x)) ** 2))

        def service(channel):
            vote = check(channel, first, second)
            if vote not in (0, 1):
                raise ValueError("expected one vote")
            return int(vote)

        (channel, index, left), (risk, q0, q1, gain, hurdle) = self.policy.choose(
            desc, gap, price, service
        )
        return (first, second)[index], dict(
            move=move,
            channel=channel,
            answer=index,
            left=left,
            risk=risk,
            probe_errors=(q0, q1),
            gain=gain,
            hurdle=hurdle,
        )

    def observe(self, x, y, transfer):
        if self.policy.pending is None:
            raise RuntimeError("select first")
        if (
            np.shape(transfer) != (16, 2)
            or np.shape(x) != (16, 4)
            or np.shape(y) != (16, 2)
        ):
            raise ValueError("expected 16 fresh observations")
        loss = [
            float(np.mean((g.predict(x) - transfer) ** 2))
            for g in self.router.pending[0]
        ]
        self.router.observe(x, y)
        self.policy.observe(loss)
        return loss

    def state(self):
        a = self.policy
        if a.pending is not None:
            raise RuntimeError("feedback pending")
        return dict(
            router=self.router.state(),
            weights=[p.tolist() for p in a.net],
            logits=a.q.tolist(),
            gain=self.gain.tolist(),
            price=self.price.tolist(),
            t=int(a.t),
            left=int(a.left),
            prior=float(a.prior),
        )

    @classmethod
    def load(cls, state):
        m = cls(
            Router.load(state["router"]),
            [np.asarray(p) for p in state["weights"]],
            np.asarray(state["logits"]),
            state["gain"],
            state["price"],
        )
        if not (
            0 <= state["left"] <= BUDGET
            and 0 <= state["t"] <= N
            and state["t"] == m.router.agent.t
        ):
            raise ValueError("invalid snapshot")
        m.policy.left = state["left"]
        m.policy.t = state["t"]
        m.policy.prior = state["prior"]
        return m

    @classmethod
    def saved(cls):
        return cls.load(
            json.loads(Path(__file__).with_name("session.json").read_text())
        )
