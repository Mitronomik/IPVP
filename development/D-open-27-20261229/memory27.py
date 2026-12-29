"""Public v0.18 interface with a restartable JSON checkpoint."""

import json
from pathlib import Path
import numpy as np
from agent27 import Monitor, load, models
from memory25 import Memory as Base


class Memory(Base):
    @classmethod
    def saved(cls):
        return cls.load(
            json.loads(Path(__file__).with_name("session.json").read_text())
        )

    @classmethod
    def fresh(cls, seed, words):
        base, _ = models(seed)
        with np.load(
            Path(__file__).with_name("raw") / f"life{seed}.npz", allow_pickle=False
        ) as z:
            return cls(words, Monitor(seed, base, net=load(z, "net0_")))

    def state(self):
        data = super().state()
        a = self.agent
        data.update(
            policy=a.policy,
            net=[v.tolist() for v in a.net],
            recent=list(a.recent),
            past=[list(p) for p in a.past],
        )
        return data

    @classmethod
    def load(cls, state):
        old = Base.load(state).agent
        a = Monitor(
            old.seed, old.weights, state["policy"], [np.array(w) for w in state["net"]]
        )
        a.__dict__.update(vars(old))
        a.recent = list(state["recent"])
        a.past = [tuple(p) for p in state["past"]]
        return cls(state["words"], a)
