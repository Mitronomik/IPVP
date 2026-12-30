"""Public observation API. A checkpoint carries routing and neural policy weights."""

from pathlib import Path
import json
import numpy as np
from agent25 import Agent
from memory22 import Memory as Base


class Memory(Base):
    @classmethod
    def saved(cls):
        return cls.load(
            json.loads(Path(__file__).with_name("session.json").read_text())
        )

    def state(self):
        a = self.agent
        if self.pending is not None or a.pending is not None:
            raise RuntimeError("waiting for feedback")
        data = {k: getattr(a, k) for k in ("seed", "method", "t", "active", "can_grow")}
        data.update(
            hist=[list(h) for h in a.history],
            evidence=[list(h) for h in a.evidence],
            born=list(a.born),
            maps=[m.tolist() for m in a.maps],
            weights=None if a.weights is None else [w.tolist() for w in a.weights],
        )
        return dict(words=list(self.words), agent=data)

    @classmethod
    def load(cls, state):
        s = state["agent"]
        weights = None if s["weights"] is None else [np.array(w) for w in s["weights"]]
        a = Agent(s["seed"], s["method"], weights)
        for k in ("t", "active", "can_grow"):
            setattr(a, k, s[k])
        a.born = list(s["born"])
        a.history = [tuple(h) for h in s["hist"]]
        a.evidence = [tuple(h) for h in s["evidence"]]
        a.maps = [np.array(m) for m in s["maps"]]
        a.count = [np.zeros(6, dtype=int) for m in a.maps]
        return cls(state["words"], a)
