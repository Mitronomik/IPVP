"""Public interface. The reader supplies the program at one requested address."""

import json
from pathlib import Path
import numpy as np
from agent22 import Agent, N, rng
from agent20 import BASE, Window, solve


def fit_record(word, x, y):
    if not isinstance(word, str) or len(word) < 2 or set(word) - set("SCQM"):
        raise ValueError("invalid program")
    w = Window([word], x, y)
    opts = [((0, j),) for j in range(4)]
    values, _ = w.scores(opts)
    return w.fit(opts[int(values.argmin())])


class Memory:
    def __init__(self, words, agent):
        if len(words) != N or len(set(words)) != N:
            raise ValueError("six distinct descriptors required")
        self.words = list(words)
        self.agent = agent
        self.pending = None

    @classmethod
    def saved(cls):
        from trial22 import SEEDS, library

        return cls(
            library(SEEDS[0], 0),
            Agent.load(
                json.loads(Path(__file__).with_name("session.json").read_text())
            ),
        )

    def select(self, x, y, read):
        if self.pending is not None:
            raise RuntimeError("finish previous query")
        if x.shape != (48, 4) or y.shape != (48, 2):
            raise ValueError("expected 48 paired observations")
        q = int(Window(self.words, x, y).features[:, 1].argmax())
        choice = self.agent.choose(
            q, *rng(self.agent.seed, 703, self.agent.t).random(2)
        )
        graphs = [fit_record(read(k), x, y) for k in choice[:2]]
        self.pending = (graphs, solve(BASE.features(x), y))
        return graphs[0], choice

    def observe(self, x, y):
        if self.pending is None:
            raise RuntimeError("select first")
        if x.shape != (16, 4) or y.shape != (16, 2):
            raise ValueError("expected 16 fresh observations")
        graphs, coef = self.pending
        losses = [float(np.mean((g.predict(x) - y) ** 2)) for g in graphs]
        base = float(np.mean((BASE.features(x) @ coef - y) ** 2))
        self.agent.observe(losses, base)
        self.pending = None
        return losses

    def state(self):
        return dict(words=self.words, agent=self.agent.state())

    @classmethod
    def load(cls, state):
        return cls(state["words"], Agent.load(state["agent"]))
