"""Public observation API with reversible JSON state between queries."""

import json
from pathlib import Path
import numpy as np
from agent23 import Recall
from memory22 import Memory as Previous


class Memory(Previous):
    @classmethod
    def saved(cls):
        return cls.load(
            json.loads(Path(__file__).with_name("session.json").read_text())
        )

    def state(self):
        a = self.agent
        if self.pending is not None or a.pending is not None:
            raise RuntimeError("finish both readings")
        if not isinstance(a, Recall):
            raise TypeError("requires Open 23 agent")
        fields = ("seed", "method", "t", "active", "lock", "allow", "draft")
        data = {k: getattr(a, k) for k in fields}
        data.update(
            hist=[list(h) for h in a.hist],
            pool=list(a.pool),
            born=list(a.born),
            sealed=list(a.sealed),
            maps=[m.tolist() for m in a.maps],
            judge={k: getattr(a.judge, k).tolist() for k in ("w", "p", "hidden")},
        )
        return dict(words=list(self.words), agent=data)

    @classmethod
    def load(cls, state):
        s = state["agent"]
        a = Recall(s["seed"], s["method"])
        for k in ("t", "active", "lock", "allow", "draft"):
            setattr(a, k, s[k])
        for k in ("born", "sealed", "pool"):
            setattr(a, k, list(s[k]))
        a.hist = [list(h) for h in s["hist"]]
        a.maps = [np.array(m) for m in s["maps"]]
        for j, m in enumerate(a.maps):
            if a.sealed[j] >= 0:
                m.setflags(write=False)
        for k in ("w", "p", "hidden"):
            setattr(a.judge, k, np.array(s["judge"][k]))
        return cls(state["words"], a)
