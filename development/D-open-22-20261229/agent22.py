"""IPVP-D 0.13. The controller sees only a query and the two read outcomes."""

from pathlib import Path
import sys
import numpy as np

PREV = Path(__file__).resolve().parents[1] / "D-open-21-20261229"
sys.path.append(str(PREV))
from address21 import Router, N, rng  # noqa: E402

METHODS = ("neural", "continuous", "reset", "simple", "initial")
LIVE = 0
ORIGINAL = 1
THRESHOLD = 0.60


def features(history):
    def avg(n):
        v = [x for x in history[-n:] if x >= 0]
        return (sum(v) + 1) / (len(v) + 2)

    a, b, c = avg(3), avg(6), avg(16)
    n = sum(v >= 0 for v in history)
    return np.array(
        [
            1.0,
            a,
            b,
            c,
            a - c,
            b - c,
            n / 16.0,
            float(bool(history) and history[-1] >= 0),
        ]
    )


class Judge:
    """Predict next observed usefulness, with a six-observation starting estimate."""

    def __init__(self, seed):
        self.hidden = rng(seed, 701).normal(0, 0.65, (8, 16))
        self.w = np.zeros(24)
        self.p = np.eye(24) * 0.1

    def project(self, histories):
        f = np.stack([features(h) for h in histories])
        return np.column_stack((f, np.tanh(f @ self.hidden)))

    def update(self, z, success):
        h = self.p @ z
        k = h / (1 + z @ h)
        self.w += k * (success - z[2] - z @ self.w)
        self.p -= np.outer(k, h)


class Agent:
    def __init__(self, seed, method="neural"):
        if method not in METHODS:
            raise ValueError(method)
        self.seed = seed
        self.method = method
        self.judge = Judge(seed)
        self.router = Router()
        self.maps = [self.router.w, self.router.w.copy()]
        self.maps[1].setflags(write=False)
        self.born = [0, 0]
        self.hist = [[], []]
        self.cover = []
        self.active = LIVE if method in ("continuous", "reset") else ORIGINAL
        self.t = 0
        self.lock = False
        self.hidden_ids = set()
        self.pending = None
        self.alarmed = False

    def freeze(self, exclude=()):
        """Only for the evaluator's post-prefix intervention."""
        self.lock = True
        self.hidden_ids = set(exclude)
        if self.active in self.hidden_ids:
            self.active = LIVE

    def choose(self, query, coin, u):
        if self.pending is not None:
            raise RuntimeError("feedback pending")
        proposals = np.array([int(m[query].argmax()) for m in self.maps])
        z = self.judge.project(self.hist)
        scores = np.clip(z[:, 2] + z @ self.judge.w, 0, 1)
        prior = self.active
        alarm = -1
        if self.method in ("neural", "simple", "reset"):
            if scores[prior] >= THRESHOLD:
                self.alarmed = False
            if (
                not self.alarmed
                and scores[prior] < THRESHOLD
                and sum(v >= 0 for v in self.hist[prior][-6:]) >= 3
            ):
                alarm = prior
                self.alarmed = True
        if self.method == "reset" and alarm >= 0 and not self.lock:
            self.router.w[:] = 0.6 * np.eye(N)
            proposals[0] = query
            self.hist[0] = []
            z[0] = self.judge.project([[]])[0]
            self.alarmed = False
        pool = [j for j in range(len(self.maps)) if j not in self.hidden_ids]
        if self.method in ("neural", "simple"):
            # Prefer a stored map at equality. Stay with the incumbent on small gaps.
            top = max(pool, key=lambda j: (scores[j], j != 0, -j))
            gap = scores[top] - scores[prior]
            if gap > 0.18 or (scores[prior] < THRESHOLD and gap > 0.025):
                self.active = top
                self.alarmed = False
        first = int(proposals[self.active])
        other = [j for j in pool if proposals[j] != first]
        probe = int(u * (N - 1))
        probe += int(probe >= first)
        if self.method in ("neural", "simple") and other and coin < 0.5:
            probe = int(proposals[other[int(u * len(other))]])
        self.pending = (query, [first, probe], proposals, z)
        return first, probe, self.active, alarm, float(scores[prior])

    def observe(self, observed, base):
        if self.pending is None:
            raise RuntimeError("choose first")
        query, ids, proposals, z = self.pending
        self.pending = None
        gains = np.clip((base - np.asarray(observed)) / max(base, 0.01), -1.0, 1.0)
        self.t += 1
        for j, addr in enumerate(proposals):
            v = -1
            if addr in ids:
                v = int(gains[ids.index(addr)] >= 0.8)
                if (
                    self.method in ("neural", "reset")
                    and not self.lock
                    and (self.method != "reset" or j == 0)
                ):
                    self.judge.update(z[j], v)
            self.hist[j] = (self.hist[j] + [v])[-16:]
        if self.lock or self.method == "initial":
            return
        self.router.update(query, ids, gains)
        if self.method not in ("neural", "simple"):
            return
        self.cover = (self.cover + [query])[-16:]
        # Commit only after pre-update predictions of the plastic map performed well.
        if (
            len(self.cover) < 16
            or len(set(self.cover)) < 5
            or sum(v == 1 for v in self.hist[0]) < 13
        ):
            return
        m = self.router.w
        if np.min(m.max(1)) < 0.45:
            return
        if any(np.sum(m.argmax(1) != saved.argmax(1)) < 2 for saved in self.maps[1:]):
            return
        frozen = m.copy()
        frozen.setflags(write=False)
        self.maps.append(frozen)
        self.hist.append(self.hist[0].copy())
        self.born.append(self.t)
        self.cover = []

    def state(self):
        if self.pending is not None:
            raise RuntimeError("complete both reads")
        return dict(
            method=self.method,
            seed=self.seed,
            t=self.t,
            active=self.active,
            alarmed=self.alarmed,
            maps=[x.tolist() for x in self.maps],
            born=list(self.born),
            hist=[list(v) for v in self.hist],
            cover=list(self.cover),
            lock=self.lock,
            hidden_ids=sorted(self.hidden_ids),
            hidden=self.judge.hidden.tolist(),
            w=self.judge.w.tolist(),
            p=self.judge.p.tolist(),
        )

    @classmethod
    def load(cls, state):
        a = cls(state["seed"], state["method"])
        for k in ("t", "active", "alarmed", "lock"):
            setattr(a, k, state[k])
        a.hist = [list(v) for v in state["hist"]]
        a.cover = list(state["cover"])
        a.born = list(state["born"])
        a.hidden_ids = set(state["hidden_ids"])
        a.maps = [np.array(m) for m in state["maps"]]
        for m in a.maps[1:]:
            m.setflags(write=False)
        a.router.w = a.maps[0]
        a.judge.hidden, a.judge.w, a.judge.p = map(
            np.asarray, (state["hidden"], state["w"], state["p"])
        )
        return a
