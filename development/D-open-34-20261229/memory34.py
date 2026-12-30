"""Public observation API and checkpoint for IPVP-D 0.25."""

from pathlib import Path
import json
import numpy as np
from agent34 import Explorer, load, describe, N
from memory32 import Memory as Previous


class Memory:
    def __init__(self, parent, net, search):
        self.parent = parent
        self.policy = Explorer("search", parent.policy, net, search)

    @classmethod
    def fresh(cls, seed, words):
        old = Previous.fresh(seed - 200000, words)
        old.router.agent.seed = seed
        with np.load(
            Path(__file__).with_name("raw") / f"life{seed}.npz", allow_pickle=False
        ) as z:
            return cls(old, load(z, "verify"), load(z, "search"))

    def select(self, x, y, read, reports, context, check, audit, tie):
        if self.policy.pending is not None or self.parent.policy.base.t >= N:
            raise RuntimeError("feedback pending or horizon reached")
        rows = np.asarray(reports)
        if (
            rows.ndim != 2
            or rows.shape[1] != 3
            or set(rows[:, 0]) != {0, 1}
            or rows[:, 0].sum() * 2 == len(rows)
            or context not in (0, 1)
            or tie not in (0, 1)
        ):
            raise ValueError("invalid reports, context or tie breaker")
        _, move = self.parent.router.select(x, y, read)
        first, second = self.parent.router.pending[0]
        gap = float(np.mean((first.predict(x) - second.predict(x)) ** 2))

        def service(j):
            return check(j, first, second)

        event, log = self.policy.choose(
            describe(rows), context, gap, service, audit, tie
        )
        ch, index, left, proposal, alternative, test, extra, eligible = event
        return (first, second)[index], dict(
            move=move,
            channel=max(ch, extra),
            answer=index,
            left=left,
            proposal=proposal,
            alternative=alternative,
            audit_errors=test,
            extra=extra,
            eligible=bool(eligible),
            risk=log[4] if eligible else None,
            expected_errors=log[5:7] if eligible else None,
            immediate=self.policy.detail[:2].tolist(),
            information=self.policy.detail[2:4].tolist(),
        )

    def observe(self, x, y, transfer):
        if self.policy.pending is None:
            raise RuntimeError("select first")
        if (
            np.shape(transfer) != (16, 2)
            or np.shape(x) != (16, 4)
            or np.shape(y) != (16, 2)
        ):
            raise ValueError("invalid observations")
        loss = [
            float(np.mean((g.predict(x) - transfer) ** 2))
            for g in self.parent.router.pending[0]
        ]
        self.parent.router.observe(x, y)
        self.policy.observe(loss)
        return loss

    def state(self):
        if self.policy.pending is not None:
            raise RuntimeError("feedback pending")
        return dict(
            parent=self.parent.state(),
            search=[a.tolist() for a in self.policy.w],
            rows=[list(r) for r in self.policy.sample.rows],
            age=list(self.policy.sample.age),
            previous=int(self.policy.prev),
            last=int(self.policy.sample.last),
            net=[w.tolist() for w in self.policy.net],
            history=self.policy.memory.vector().tolist(),
        )

    @classmethod
    def load(cls, state):
        m = cls(
            Previous.load(state["parent"]),
            [np.asarray(w) for w in state["net"]],
            [np.asarray(w) for w in state["search"]],
        )
        h = np.asarray(state["history"])
        if h.shape != (30,) or not np.isfinite(h).all() or h.min() < 0 or h.max() > 1:
            raise ValueError("invalid history")
        m.policy.memory.err[:] = h[:6].reshape(3, 2)
        m.policy.memory.s[:] = h[6:].reshape(3, 2, 4)
        rows = state["rows"]
        age = state["age"]
        if (
            len(rows) != 2
            or len(age) != 2
            or any(len(row) > 12 or any(x not in range(4) for x in row) for row in rows)
            or any(t not in range(49) for t in age)
        ):
            raise ValueError("invalid observations")
        m.policy.sample.rows = [list(r) for r in rows]
        m.policy.sample.age = list(age)
        m.policy.sample.last = state["last"]
        m.policy.prev = state["previous"]
        return m

    @classmethod
    def saved(cls):
        return cls.load(
            json.loads(Path(__file__).with_name("session.json").read_text())
        )
