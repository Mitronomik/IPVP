"""Continuous v0.22 public interface. No labels or paths in the checkpoint."""

import json
from pathlib import Path
import numpy as np
from agent31 import (
    PREV,
    Policy,
    standard,
    backbone,
    load,
    bellman,
    N,
    PRICES,
    BUDGET,
    describe,
    sigmoid,
)
from memory27 import Memory as Router


class Memory:
    def __init__(self, router, net, q, w, gain, price):
        self.router = router
        self.gain = np.asarray(gain)
        self.price = np.asarray(price)
        self.policy = Policy("repair", net, q, w, bellman(self.gain, self.price))

    @classmethod
    def fresh(cls, seed, words):
        a = backbone(seed - 100000)[0]
        a.seed = seed
        with np.load(
            Path(__file__).with_name("raw") / f"life{seed}.npz", allow_pickle=False
        ) as z, np.load(
            PREV / "raw" / f"life{seed-100000}.npz", allow_pickle=False
        ) as old:
            return cls(
                Router(words, a),
                load(z, "net"),
                z["q"],
                load(z, "w"),
                old["gains0"],
                old["tprice"],
            )

    def select(self, x, y, read, reports, price, check, propose=standard):
        if self.policy.pending is not None:
            raise RuntimeError("feedback pending")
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

        (
            (channel, index, left, proposal, alternative),
            (risk, q, cost, value, g0, g1),
        ) = self.policy.choose(desc, gap, int(price), service, propose)
        return (first, second)[index], dict(
            move=move,
            channel=channel,
            answer=index,
            left=left,
            proposal=proposal,
            alternative=alternative,
            changed=(int(channel >= 0) != proposal),
            risk=risk,
            probe_error=q,
            cost=cost,
            value=value,
            gate=(g0, g1),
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
            critic=[p.tolist() for p in a.w],
            gate=a.gate.tolist(),
            last=float(a.last),
        )

    @classmethod
    def load(cls, state):
        m = cls(
            Router.load(state["router"]),
            [np.asarray(p) for p in state["weights"]],
            sigmoid(np.asarray(state["logits"])),
            [np.asarray(p) for p in state["critic"]],
            state["gain"],
            state["price"],
        )
        a = m.policy
        a.q = np.array(state["logits"])
        a.gate = np.array(state["gate"])
        a.last = state["last"]
        if a.gate.shape != (2,) or not np.isfinite(a.gate).all():
            raise ValueError("invalid gate")
        if not (
            0 <= state["left"] <= BUDGET
            and 0 <= state["t"] <= N
            and state["t"] == m.router.agent.t
        ):
            raise ValueError("invalid snapshot")
        m.policy.left = state["left"]
        m.policy.t = state["t"]
        return m

    @classmethod
    def saved(cls):
        return cls.load(
            json.loads(Path(__file__).with_name("session.json").read_text())
        )
