"""Public observation API. A validation service receives two graphs only on purchase."""

import json
from pathlib import Path
import numpy as np
from agent28 import routes, Policy, features, PRICES, BUDGET, load, rng
from memory27 import Memory as Base
from memory22 import fit_record, solve, BASE, Window


class Memory(Base):
    def __init__(self, words, agent, policy):
        super().__init__(words, agent)
        self.policy = policy

    @classmethod
    def fresh(cls, seed, words):
        with np.load(
            Path(__file__).with_name("raw") / f"life{seed}.npz", allow_pickle=False
        ) as z:
            return cls(words, routes(seed)[0], Policy(load(z, "net0_")))

    @classmethod
    def saved(cls):
        return cls.load(
            json.loads(Path(__file__).with_name("session.json").read_text())
        )

    def state(self):
        data = super().state()
        data.update(
            value=[v.tolist() for v in self.policy.net], left=int(self.policy.left)
        )
        return data

    @classmethod
    def load(cls, state):
        m = Base.load(state)
        if not isinstance(state["left"], int) or not 0 <= state["left"] <= BUDGET:
            raise ValueError("invalid balance")
        return cls(
            m.words,
            m.agent,
            Policy([np.array(v) for v in state["value"]], state["left"]),
        )

    def select(self, x, y, read, channel, price, check, position=None):
        if self.pending is not None:
            raise RuntimeError("feedback pending")
        if channel not in (0, 1) or price not in PRICES:
            raise ValueError("invalid offer")
        if x.shape != (48, 4) or y.shape != (48, 2):
            raise ValueError("expected 48 paired observations")
        q = int(Window(self.words, x, y).features[:, 1].argmax())
        pos = self.agent.t if position is None else int(position)
        move = self.agent.choose(q, *rng(self.agent.seed, 703, pos).random(2))
        graphs = tuple(fit_record(read(j), x, y) for j in move[:2])
        self.pending = (graphs, solve(BASE.features(x), y))
        index, paid, risk, gain = self.policy.choose(
            features(self.agent), int(channel), int(price), lambda: check(*graphs)
        )
        return graphs[index], dict(
            move=move,
            second=index,
            paid=paid,
            risk=risk,
            gain=gain,
            left=self.policy.left,
        )
