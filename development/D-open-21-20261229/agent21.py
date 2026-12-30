"""IPVP-D 0.12. All search choices use only past observations and proposed graphs."""

from dataclasses import dataclass
from pathlib import Path
import sys
import numpy as np

PREV = Path(__file__).resolve().parents[1] / "D-open-20-20261229"
sys.path.append(str(PREV))
from agent20 import Window, Graph, Ranker, rng  # noqa: E402
from complement20 import context, pick  # noqa: E402
from memory20 import Memory  # noqa: E402

METHODS = ("base", "correlation", "residual", "joint")
D, H = 19, 32


@dataclass
class Panel:
    graphs: list
    ids: list
    audit: np.ndarray
    inputs: np.ndarray
    cost: int

    def predict(self, x):
        return np.stack([g.predict(x) for g in self.graphs])


def propose(words, ranker, x, y, index=None):
    """Simulated index routing is upstream of the controller. No fault flag is supplied."""
    assert x.shape == (60, 4) and y.shape == (60, 2) and len(words) >= 3
    w = Window(words, x[:48], y[:48])
    lead, f = context(w)
    menus = [pick(lead, f[:, 1]), pick(lead, f[:, 3]), pick(lead, ranker.scores(f))]
    if index is not None:
        menus[1] = [int(index[k]) for k in menus[1]]
    graphs = [w.fit(())]
    cost = 0
    for ids in menus:
        g, _, _, charge = w.search(ids)
        graphs.append(g)
        cost += charge
    preds = np.stack([g.predict(x[48:]) for g in graphs])
    errors = ((preds - y[48:]) ** 2).mean(2)
    audit = errors.mean(1)
    train = np.array([np.mean((g.predict(x[:48]) - y[:48]) ** 2) for g in graphs])
    features = []
    for j, g in enumerate(graphs[1:], 1):
        gap = errors[0] - errors[j]
        features.append(
            [
                1.0,
                audit[0],
                audit[j],
                gap.mean(),
                gap[:6].mean(),
                gap[6:].mean(),
                (gap > 0).mean(),
                gap.std(),
                train[0],
                train[j],
                train[0] - train[j],
                np.mean((preds[0] - preds[j]) ** 2),
                np.mean((preds[j] - preds[1:]) ** 2),
                len(g.keys) / 2,
                (len(g.weights) - 4) / 12,
                f[lead, 1],
                np.mean(y[48:] ** 2),
                np.std(y[:48]),
                max(f[k, 1] for k in menus[j - 1]),
            ]
        )
    return Panel(graphs, menus, audit, np.clip(np.asarray(features), -2, 2), cost)


class Gate:
    """A shared nonlinear estimate of future gain over a graph without stored modules."""

    def __init__(self, seed):
        self.hidden = rng(seed, 601).normal(0, 0.55, (D, H))
        self.w = np.zeros(D + H)
        self.p = np.eye(D + H) * 0.5
        self.n = 0

    def project(self, f):
        return np.column_stack([f, np.tanh(f @ self.hidden)])

    def estimate(self, panel):
        benefit = panel.inputs[:, 3] + self.project(panel.inputs) @ self.w
        # A proposal which is itself the base has exactly zero incremental effect.
        return np.r_[
            0.0, [v if g.keys else 0.0 for v, g in zip(benefit, panel.graphs[1:])]
        ]

    def update(self, panel, losses):
        z = self.project(panel.inputs)
        for j, h in enumerate(z, 1):
            if not panel.graphs[j].keys:
                continue
            ph = self.p @ h
            k = ph / (1 + h @ ph)
            target = np.clip(losses[0] - losses[j], -1.0, 1.0)
            self.w += k * (target - panel.inputs[j - 1, 3] - h @ self.w)
            self.p -= np.outer(k, ph)
            self.n += 1

    def state(self):
        return dict(
            hidden=self.hidden.tolist(), w=self.w.tolist(), p=self.p.tolist(), n=self.n
        )

    @classmethod
    def load(cls, z):
        a = cls(0)
        a.hidden, a.w, a.p, a.n = (
            np.array(z["hidden"]),
            np.array(z["w"]),
            np.array(z["p"]),
            z["n"],
        )
        return a


def warning(scores):
    return bool(max(scores[1], scores[3]) - max(0.0, scores[2]) >= 0.02)


class Agent:
    """Streaming API. Predict each command before observe(). Window boundaries are internal."""

    def __init__(self, words, ranker, gate, clock, learn=True):
        self.words = list(words)
        self.ranker = ranker
        self.gate = gate
        self.clock = clock
        self.learn = learn
        self.buf = []
        self.t = 0
        self.next = 60
        self.panel = None
        self.action = 0
        self.total = np.zeros(4)
        self.elapsed = 0

    @classmethod
    def saved(cls, series=1610001, i=0, learn=False):
        memory = Memory.saved(series - 100000, i)
        seed = series + 500 + i
        with np.load(Path(__file__).resolve().parent / f"raw/train{series}.npz") as f:
            gate = Gate.load(
                {k: f[f"{i}_{k}"].tolist() for k in ("w", "hidden", "p", "n")}
            )
        return cls(memory.words, memory.ranker, gate, seed, learn)

    def predict(self, x):
        if self.panel is None:
            return np.zeros(2)
        return self.panel.graphs[self.action].predict(x[None])[0]

    def observe(self, x, y):
        if self.panel is not None:
            self.total += np.mean((self.panel.predict(x[None])[:, 0] - y) ** 2, axis=1)
            self.elapsed += 1
        self.buf = (self.buf + [np.r_[x, y]])[-60:]
        self.t += 1
        if self.t != self.next:
            return
        if self.panel is not None and self.learn:
            self.gate.update(self.panel, self.total / self.elapsed)
        rows = np.array(self.buf)
        self.panel = propose(self.words, self.ranker, rows[:, :4], rows[:, 4:])
        self.action = int(self.gate.estimate(self.panel).argmax())
        self.total = np.zeros(4)
        self.elapsed = 0
        self.next = self.t + int(rng(self.clock, 602, self.t).integers(10, 17))

    def state(self):
        return dict(
            words=self.words,
            ranker=self.ranker.state(),
            gate=self.gate.state(),
            clock=self.clock,
            learn=self.learn,
            buf=np.asarray(self.buf).tolist(),
            t=self.t,
            next=self.next,
            total=self.total.tolist(),
            elapsed=self.elapsed,
            action=self.action,
            panel=None
            if self.panel is None
            else dict(
                graphs=[[g.keys, g.weights.tolist()] for g in self.panel.graphs],
                ids=self.panel.ids,
                audit=self.panel.audit.tolist(),
                inputs=self.panel.inputs.tolist(),
                cost=self.panel.cost,
            ),
        )

    @classmethod
    def load(cls, z):
        a = cls(
            z["words"],
            Ranker.load(z["ranker"]),
            Gate.load(z["gate"]),
            z["clock"],
            z["learn"],
        )
        a.buf = [np.array(r) for r in z["buf"]]
        a.t, a.next, a.action, a.elapsed = z["t"], z["next"], z["action"], z["elapsed"]
        a.total = np.array(z["total"])
        p = z["panel"]
        if p:
            a.panel = Panel(
                [
                    Graph(tuple(map(tuple, keys)), np.array(coef))
                    for keys, coef in p["graphs"]
                ],
                p["ids"],
                np.array(p["audit"]),
                np.array(p["inputs"]),
                p["cost"],
            )
        return a
