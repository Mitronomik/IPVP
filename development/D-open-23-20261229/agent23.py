"""IPVP-D 0.14. Only query, exploration coins and the two noisy losses reach this agent."""

import sys
from pathlib import Path
import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1] / "D-open-22-20261229"))
from agent22 import Judge, N, Agent  # noqa: E402

METHODS = ("full", "random", "rule", "single", "simple13", "neural13", "continuous")


def make(seed, name):
    if name in METHODS[4:]:
        return Agent(seed, name.removesuffix("13"))
    return Recall(seed, name)


class Recall:
    """Shared online value head and a variable list of separately trained linear routers."""

    def __init__(self, seed, method="full"):
        self.seed = seed
        self.method = method
        self.judge = Judge(seed)
        self.maps = [np.eye(N)]
        self.maps[0].setflags(write=False)
        self.born = [0]
        self.sealed = [0]
        self.hist = [[]]
        self.pool = [0]
        self.t = 0
        self.draft = None
        self.active = 0
        self.pending = None
        self.lock = False
        self.allow = True

    def _open(self):
        self.draft = len(self.maps)
        self.maps.append(np.zeros((N, N)))
        self.born.append(self.t)
        self.sealed.append(-1)
        self.hist.append([])
        self.pool.append(self.draft)

    def choose(self, query, coin, u):
        if self.pending is not None:
            raise RuntimeError("feedback pending")
        # A low forecast across all accessible maps triggers allocation, even before
        # any feedback from this query. The clock is used for logging only.
        z = self.judge.project([self.hist[i] for i in self.pool])
        scores = np.clip(z[:, 2] + z @ self.judge.w, 0, 1)
        best = int(scores.argmax())
        value = float(scores[best])
        created = -1
        if self.allow and not self.lock and self.draft is None and value < 0.39:
            self._open()
            created = self.draft
            z = np.vstack([z, self.judge.project([[]])])
            scores = np.append(scores, 0.5)
            best = len(scores) - 1
        self.active = self.pool[best]
        proposals = [int(self.maps[i][query].argmax()) for i in self.pool]
        first = proposals[best]
        probe = int(u * (N - 1))
        probe += int(probe >= first)
        if self.method != "random":
            # Use the best competing forecast. Reserve the probe for exploration
            # while the new layer still has no positive match for this query.
            competing = [k for k, a in enumerate(proposals) if a != first]
            if competing:
                probe = proposals[max(competing, key=lambda k: scores[k])]
            if self.draft is not None:
                row = self.maps[self.draft][query]
                if row.max() < 0.5:
                    unknown = [a for a in range(N) if a != first and row[a] == 0]
                    if unknown:
                        probe = unknown[int(coin * len(unknown))]
        self.pending = query, [first, probe], proposals, z
        return first, probe, self.active, created, value

    def observe(self, observed, base):
        if self.pending is None:
            raise RuntimeError("choose first")
        query, ids, proposals, z = self.pending
        self.pending = None
        self.t += 1
        # Thresholds refer to observed noisy losses, never clean evaluation data.
        good = [int(err < 0.010 and err < 0.35 * base) for err in observed]
        for k, i in enumerate(self.pool):
            a = proposals[k]
            if a in ids:
                v = good[ids.index(a)]
                if not self.lock and self.method != "rule":
                    self.judge.update(z[k], v)
            else:
                v = -1
            self.hist[i] = (self.hist[i] + [v])[-16:]
        if self.lock or self.draft is None:
            return
        i = self.draft
        w = self.maps[i]
        # Delta learning with a per-address target from noisy predictive success.
        w[query, ids] += 0.72 * (2 * np.asarray(good) - 1 - w[query, ids])
        if w.max(1).min() >= 0.5 and len(set(w.argmax(1))) == N:
            self.sealed[i] = self.t
            w.setflags(write=False)
            self.draft = None
            if self.method == "single":
                self.pool = [0, i]

    def fork(self, freeze=True, exclude=(), random=False):
        from copy import deepcopy

        assert self.pending is None
        a = deepcopy(self)
        a.allow = False
        a.lock = freeze
        a.pool = [j for j in a.pool if j not in exclude]
        if a.draft in exclude:
            a.draft = None
        if random:
            a.method = "random"
        for i, m in enumerate(a.maps):
            if a.sealed[i] >= 0:
                m.setflags(write=False)
        return a
