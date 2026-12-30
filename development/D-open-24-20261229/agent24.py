"""Open 24. A routing bank, a learned admission policy and row-local writes."""

import sys
from pathlib import Path
import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1] / "D-open-23-20261229"))
from agent23 import Recall, N  # noqa: E402
from agent22 import rng  # noqa: E402

METHODS = ("learned", "strict", "forced", "rule", "two", "off", "v14")
CAP = 8


class Gate:
    """One-step prediction on previously known links. No task labels or change flags."""

    def __init__(self, seed):
        self.hidden = rng(seed, 240).normal(0, 0.65, (8, 16))
        self.w = np.zeros(24)
        self.p = np.eye(24) * 0.4

    def predict(self, history, known):
        failures = [int(v < 0) for q, v in history]
        bad = set(q for q, v in history if v < 0)
        x = np.array(
            [
                1.0,
                sum(failures) / 8,
                sum(failures[-3:]) / 3,
                len(bad) / 6,
                float(bool(failures) and failures[-1]),
                known / 6,
                sum(failures[-2:]) / 2,
                len(history) / 8,
            ]
        )
        z = np.r_[x, np.tanh(x @ self.hidden)]
        return float(np.clip(0.1 + z @ self.w, 0, 1)), z

    def learn(self, z, miss):
        u = self.p @ z
        k = u / (1 + z @ u)
        self.w += k * (float(miss) - 0.1 - z @ self.w)
        self.p -= np.outer(k, u)


def known(m):
    return m.max(1) >= 0.5


def complete(m):
    return bool(known(m).all() and len(set(m.argmax(1))) == N)


class Agent:
    def __init__(self, seed, method="learned"):
        self.seed = seed
        self.method = method
        self.gate = Gate(seed)
        self.maps = [np.eye(N)]
        self.count = [np.zeros(N, dtype=int)]
        self.born = [0]
        self.active = 0
        self.history = []
        self.evidence = []
        self.t = 0
        self.pending = None
        self.lock = False
        self.exclude = set()
        self.repair = True

    def fork(self, exclude=(), lock=True):
        from copy import deepcopy

        assert self.pending is None
        a = deepcopy(self)
        a.exclude = set(exclude)
        a.lock = lock
        if a.active in a.exclude:
            a.activate(0)
        return a

    def activate(self, j):
        self.active = j
        self.history = []

    def options(self):
        support = []
        for j, m in enumerate(self.maps):
            if j in self.exclude or j == self.active:
                continue
            score = 0
            for q, a, b, x, y in self.evidence:
                row = m[q]
                k = int(row.argmax())
                if row[k] < 0.5:
                    continue
                if k in (a, b):
                    score += 1 if (x if k == a else y) else -1
            support.append((score, j))
        return sorted(support, reverse=True)

    def choose(self, query, coin, u):
        if self.pending is not None:
            raise RuntimeError("feedback pending")
        q = int(query)
        idx = self.active
        old = self.maps[idx]
        mask = known(old)
        n = int(mask.sum())
        value, z = self.gate.predict(self.history, n)
        bad = [k for k, v in self.history if v < 0]
        alt = self.options()
        full = complete(old)
        ordinary = len(set(bad)) >= 3
        decision = ordinary
        if not full:
            if self.method == "strict":
                decision = False
            elif self.method == "forced":
                decision = bool(bad)
            elif self.method == "two":
                decision = ordinary and sum(not complete(m) for m in self.maps) < 2
            elif self.method in ("learned", "off"):
                decision = bool(bad) and value >= 0.45
        event = 0
        if bad and alt and alt[0][0] >= 2:
            self.activate(alt[0][1])
            event = 1
        elif decision and n >= 3 and len(self.maps) < CAP and not self.lock:
            self.maps.append(np.zeros((N, N)))
            self.count.append(np.zeros(N, dtype=int))
            self.born.append(self.t)
            self.activate(len(self.maps) - 1)
            event = 2 if full else 3
        if event:
            self.evidence = []
            value_now, z = self.gate.predict(
                [], int(known(self.maps[self.active]).sum())
            )
            alt = self.options()
        m = self.maps[self.active]
        row = m[q]
        first = int(row.argmax())
        # Compare an old proposal or search for a repair on a disputed row.
        candidates = [k for k in range(N) if k != first]
        probe = candidates[int(u * len(candidates))]
        if row[first] < 0.5 or self.count[self.active][q] > 0:
            fresh = [k for k in candidates if row[k] == 0]
            if fresh:
                probe = fresh[int(coin * len(fresh))]
        elif alt:
            competing = [
                int(self.maps[j][q].argmax())
                for _, j in alt
                if self.maps[j][q].max() >= 0.5 and self.maps[j][q].argmax() != first
            ]
            if competing:
                probe = competing[int(coin * len(competing))]
        self.pending = q, first, probe, z
        return first, probe, self.active, event, value

    def observe(self, observed, base):
        if self.pending is None:
            raise RuntimeError("choose first")
        q, a, b, z = self.pending
        self.pending = None
        self.t += 1
        x, y = [int(e < 0.010 and e < 0.35 * base) for e in observed]
        self.evidence = (self.evidence + [(q, a, b, x, y)])[-8:]
        j = self.active
        row = self.maps[j][q]
        confirmed = row[a] >= 0.5
        if confirmed:
            self.history = (self.history + [(q, 1 if x else -1)])[-8:]
            if not self.lock and self.method != "off":
                self.gate.learn(z, not x)
        if self.lock or j == 0:
            return
        if confirmed:
            self.count[j][q] = 0 if x else self.count[j][q] + 1
            if x or self.count[j][q] < 2 or not self.repair:
                return
            row[:] = 0
            self.count[j][q] = 0
        row[[a, b]] += 0.72 * (2 * np.array([x, y]) - 1 - row[[a, b]])
        if row.max() < 0:
            row[:] = 0


def make(seed, name):
    return Recall(seed) if name == "v14" else Agent(seed, name)
