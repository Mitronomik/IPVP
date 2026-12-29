"""IPVP-D 0.23. Live decisions and restart between offers."""

import json
from pathlib import Path
import numpy as np
from agent32 import Review, advice, backbone, load, bellman, N, PRICES, BUDGET, describe
from learn32 import D, WIDTH
from agent31 import PREV as SCHOOL
from memory27 import Memory as Router


class Memory:
    def __init__(self, router, net, q, w, actor, gain, price):
        self.router = router
        self.gain = np.asarray(gain)
        self.price = np.asarray(price)
        self.q = np.asarray(q)
        self.policy = Review(
            "review", net, self.q, w, bellman(self.gain, self.price), actor
        )

    @classmethod
    def fresh(cls, seed, words):
        a = backbone(seed - 200000)[0]
        a.seed = seed
        with np.load(
            Path(__file__).with_name("raw") / f"life{seed}.npz", allow_pickle=False
        ) as z, np.load(
            SCHOOL / "raw" / f"life{seed-200000}.npz", allow_pickle=False
        ) as old:
            return cls(
                Router(words, a),
                load(z, "net"),
                z["q"],
                load(z, "w"),
                z["actor"],
                old["gains0"],
                old["tprice"],
            )

    def select(self, x, y, read, reports, price, check, audit, fee=1, propose=advice):
        if self.policy.pending is not None:
            raise RuntimeError("feedback pending")
        if self.policy.base.t >= N or fee not in (1, 3) or price not in PRICES:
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

        event, log = self.policy.choose(
            desc, gap, int(price), service, audit, fee, propose
        )
        ch, index, left, proposal, alternative, test, _, _ = event
        return (first, second)[index], dict(
            move=move,
            channel=ch,
            answer=index,
            left=left,
            proposal=proposal,
            alternative=alternative,
            audit_errors=test,
            changed=int(ch >= 0) != proposal,
            risk=log[0],
            value=log[3],
            audit_score=log[4],
            buy_score=log[5],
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
        return dict(
            router=self.router.state(),
            weights=[p.tolist() for p in a.base.net],
            q=self.q.tolist(),
            actor=a.actor.tolist(),
            critic=[p.tolist() for p in a.base.w],
            gain=self.gain.tolist(),
            price=self.price.tolist(),
            state=a.state().tolist(),
        )

    @classmethod
    def load(cls, state):
        m = cls(
            Router.load(state["router"]),
            [np.asarray(p) for p in state["weights"]],
            np.asarray(state["q"]),
            [np.asarray(p) for p in state["critic"]],
            np.asarray(state["actor"]),
            state["gain"],
            state["price"],
        )
        v = np.asarray(state["state"], float)
        a = m.policy
        if (
            v.shape != (D + 15,)
            or not np.isfinite(v).all()
            or a.actor.shape != (WIDTH,)
            or not np.isfinite(a.actor).all()
        ):
            raise ValueError("invalid state")
        if not (
            v[0] == m.router.agent.t
            and 0 <= v[0] <= N
            and 0 <= v[1] <= BUDGET
            and int(v[1]) == v[1]
        ):
            raise ValueError("bad horizon or budget")
        b = a.base
        b.t, b.left = map(int, v[:2])
        b.last = v[2]
        b.gate[:] = v[3:5]
        a.x[:] = v[5 : 5 + D]
        a.since = int(v[-10])
        a.rate = None if v[-9] == -1 else v[-9]
        a.history = [float(h) for h in v[-8:] if h >= 0]
        return m

    @classmethod
    def saved(cls):
        return cls.load(
            json.loads(Path(__file__).with_name("session.json").read_text())
        )
