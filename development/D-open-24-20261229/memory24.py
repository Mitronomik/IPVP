"""Public observation API for live use and continuation from a checkpoint."""

import json
from pathlib import Path
import numpy as np
from agent24 import Agent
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
        data = {
            k: getattr(a, k)
            for k in ("seed", "method", "t", "active", "lock", "repair")
        }
        data.update(
            hist=[list(h) for h in a.history],
            evidence=[list(h) for h in a.evidence],
            born=list(a.born),
            exclude=sorted(a.exclude),
            maps=[m.tolist() for m in a.maps],
            count=[v.tolist() for v in a.count],
            gate={k: getattr(a.gate, k).tolist() for k in ("w", "p", "hidden")},
        )
        return dict(words=list(self.words), agent=data)

    @classmethod
    def load(cls, state):
        s = state["agent"]
        a = Agent(s["seed"], s["method"])
        for k in ("t", "active", "lock", "repair"):
            setattr(a, k, s[k])
        a.born = list(s["born"])
        a.history = [tuple(h) for h in s["hist"]]
        a.evidence = [tuple(h) for h in s["evidence"]]
        a.exclude = set(s["exclude"])
        a.maps = [np.array(m) for m in s["maps"]]
        a.count = [np.array(m) for m in s["count"]]
        for k in ("w", "p", "hidden"):
            setattr(a.gate, k, np.array(s["gate"][k]))
        return cls(state["words"], a)
