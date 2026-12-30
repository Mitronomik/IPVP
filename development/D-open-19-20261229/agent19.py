"""IPVP-D 0.10. Bounded execution of graph edits, no simulator labels."""

from dataclasses import dataclass
from pathlib import Path
import sys
import numpy as np

PREV = Path(__file__).resolve().parents[1] / "D-open-18-20261228"
sys.path.append(str(PREV))
from agent18 import (  # noqa: E402
    Agent,
    Graph,
    Monitor,
    solve,
    rng,
    forward_cost,
    fit_cost,
    RATE,
    SPACE,
    HORIZON,
    Exhausted,
    make as old,
)
from agent17 import BASE  # noqa: E402

OPS = "SCQM"
GROUPS = (
    "library",
    "fresh",
    "random",
    "recent",
    "single",
    "v09",
    "small",
    "large",
    "scheduled",
)
SLOTS = 6


def execute(x, word, axis):
    """Emit a new unit per instruction, with skip readouts from every layer."""
    v = x[:, axis]
    cols = [BASE.features(x)]
    for op in word:
        if op == "S":
            v = np.sin(np.pi * v)
        elif op == "C":
            v = np.cos(np.pi * v)
        elif op == "Q":
            v = 2 * v * v - 1
        elif op == "M":
            v = v * x[:, (axis + 1) % 4]
        else:
            raise ValueError(op)
        cols.append(v)
    return np.column_stack(cols)


@dataclass
class Chain:
    word: str
    axis: int
    w: np.ndarray
    reused: bool = False

    def predict(self, x):
        return execute(x, self.word, self.axis) @ self.w

    @property
    def width(self):
        return len(self.w)

    def cost(self):
        return self.w.size + len(self.word) + 3

    def dump(self):
        return [self.word, self.axis, self.w.tolist(), self.reused]

    @classmethod
    def load(cls, z):
        return cls(z[0], z[1], np.asarray(z[2]), z[3])


def bindings(x, word):
    return np.stack([execute(x, word, j) for j in range(4)])


def screen(x, y, words):
    """Fit on the earlier part, score all four bindings on the later part."""
    split = len(x) - max(4, len(x) // 4)
    results = {}
    for length in sorted(set(map(len, words))):
        group = [w for w in words if len(w) == length]
        h = np.stack([bindings(x, w) for w in group])
        coeff = solve(h[:, :, :split], y[:split])
        mse = np.mean((h[:, :, split:] @ coeff - y[split:]) ** 2, axis=(2, 3))
        for w, err in zip(group, mse):
            j = int(err.argmin())
            results[w] = (float(err[j]) + 0.0015 * length, j)
    return results


def draw_word(r, length):
    return "".join(OPS[i] for i in r.integers(4, size=length))


def matched(r, words, donor=()):
    out = []
    for w in words:
        k = next((v for v in donor if len(v) == len(w) and v not in out), None)
        while k is None or k in out:
            k = draw_word(r, len(w))
        out.append(k)
    return out


class Builder(Agent):
    def __init__(self, rule, seed, fixed=None, rate=RATE, space=SPACE):
        super().__init__("scratch", None, rate, space)
        self.rule = rule
        self.seed = seed
        self.fixed = None if fixed is None else list(fixed)
        self.monitor = Monitor(seed)
        self.book = {}
        self.parents = []
        self.pending = None
        self.event = None
        self.reserve()

    def storage(self):
        if not hasattr(self, "book"):
            return super().storage()
        extra = 12 + sum(
            v.size for v in vars(self.monitor).values() if isinstance(v, np.ndarray)
        )
        extra += sum(len(w) + 5 for w in self.book) + sum(
            len(w) + 1 for w in self.parents + (self.fixed or [])
        )
        if self.pending:
            extra += 6 + self.pending["one"].cost() + self.pending["trial"].cost()
        return super().storage() + extra

    def embedding(self, w):
        count, avg, last, _ = self.book.get(w, (0, 0.0, 0, 0))
        v = [
            1.0,
            min(len(w) / 5, 1.0),
            avg,
            min(count / 6, 1.0),
            1 / (1 + (self.t - last) / 100),
        ]
        v.extend(w.count(k) / len(w) for k in OPS)
        v.extend(float(w[-1] == k) for k in OPS)
        return self.monitor.project(np.asarray(v))

    def rank(self):
        if self.rule == "recent":
            return sorted(self.book, key=lambda w: -self.book[w][2])
        return sorted(
            self.book,
            key=lambda w: -(self.embedding(w) @ self.monitor.w + 0.3 * self.book[w][1]),
        )

    def proposals(self):
        if self.fixed is not None:
            return {w: "stored" for w in self.fixed}
        if self.rule == "single":
            return {}
        r = rng(self.seed, 411, self.t)
        selected = self.rank()[:3]
        if self.rule == "random":
            selected = matched(r, selected)
        words = {w: "stored" for w in selected}
        if self.parents:
            words.setdefault(self.parents[0], "incumbent")
        parents = self.parents + selected
        tries = 0
        while len(words) < SLOTS:
            tries += 1
            if not parents or r.random() < 0.42 or tries > 24:
                k = draw_word(r, int(r.integers(2, 4)))
                origin = "new"
            else:
                p = parents[r.integers(len(parents))]
                j = int(r.integers(len(p)))
                u = OPS[r.integers(4)]
                mode = r.integers(4)
                if mode == 0:
                    k = p + u
                    origin = "extend"
                elif mode == 1 and len(parents) > 1:
                    q = parents[r.integers(len(parents))]
                    k = p[: j + 1] + q[int(r.integers(len(q))) :]
                    origin = "splice"
                elif mode == 2 and len(p) > 2:
                    k = p[:j] + p[j + 1 :]
                    origin = "delete"
                else:
                    k = p[:j] + u + p[j + 1 :]
                    origin = "mutate"
            if (
                k not in words
                and len(k) >= 2
                and len(k) * 3 < self.space
                and k not in parents
            ):
                words[k] = origin
        return words

    def adapt(self):
        if self.age == 12:
            self.parents = []
        buf = np.asarray(self.buf)
        x, y = buf[:, :4], buf[:, 4:]
        n = len(x)
        cut = n - max(4, n // 4)
        self.pay(512 + len(self.book) * 720)
        proposals = self.proposals()
        words = list(OPS) + list(proposals)
        self.pay(
            sum(
                4 * (fit_cost(cut, 4 + len(w)) + forward_cost(n, 4 + len(w)))
                for w in words
            )
        )
        results = screen(x, y, words)
        order = sorted(words, key=lambda w: results[w][0])
        best = order[0]
        primitive = min(OPS, key=lambda w: results[w][0])

        def graph(w):
            self.pay(fit_cost(n, 4 + len(w)) + forward_cost(n, 4 + len(w)))
            j = results[w][1]
            return Chain(w, j, solve(execute(x, w, j), y), proposals.get(w) == "stored")

        g = graph(best)
        one = graph(primitive)
        self.pay(
            HORIZON * (forward_cost(1, g.width) + forward_cost(1, one.width)) + 3500
        )
        if self.pending is not None:
            raise RuntimeError("unscored trial")
        self.pending = dict(t=self.t, one=one, trial=g, n=0, delta=0.0)
        self.parents = (
            [w for w in order if len(w) > 1][:2] if self.fixed is None else []
        )
        if self.storage() + g.cost() - self.g.cost() > self.space:
            self.pending = None
            self.parents = []
            raise Exhausted
        self.event = (best, g.axis, proposals.get(best, "single"), proposals, results)
        return g

    def step(self, x, y):
        done = None
        p = self.pending
        if p:
            a = p["one"].predict(x[None])[0]
            b = p["trial"].predict(x[None])[0]
            p["delta"] += float(np.mean((a - y) ** 2 - (b - y) ** 2))
            p["n"] += 1
            if p["n"] == HORIZON:
                gain = p["delta"] / HORIZON
                w = p["trial"].word
                saved = False
                if (
                    len(w) > 1
                    and self.fixed is None
                    and self.rule not in ("single", "fresh")
                ):
                    self.monitor.update(self.embedding(w), gain)
                    if gain >= 0.02 or w in self.book:
                        count, avg, last, wins = self.book.get(w, (0, 0.0, 0, 0))
                        new = (
                            count + 1,
                            (avg * count + gain) / (count + 1),
                            self.t + 1 if gain >= 0.02 else last,
                            wins + int(gain >= 0.02),
                        )
                        if count or self.storage() + len(w) + 5 <= self.space:
                            self.book[w] = new
                            saved = not count
                done = (p["t"], w, p["trial"].axis, gain, saved)
                self.pending = None
        self.event = None
        pred, event = super().step(x, y)
        ev = self.event
        self.event = None
        if event[0]:
            self.parents = []
        return pred, event, ev, done

    def state(self):
        out = super().state()
        m = self.monitor
        out["monitor"] = [m.hidden.tolist(), m.w.tolist(), m.inv.tolist(), m.updates]
        out["book"] = {w: list(v) for w, v in self.book.items()}
        p = self.pending
        if p:
            out["pending"] = {**p, "one": p["one"].dump(), "trial": p["trial"].dump()}
        return out

    @classmethod
    def load(cls, state):
        a = cls(
            state["rule"], state["seed"], state["fixed"], state["rate"], state["space"]
        )
        for k, v in state.items():
            if k not in ("buf", "g", "book", "pending", "monitor"):
                setattr(a, k, list(v) if k in ("err", "parents") else v)
        a.buf = [np.array(r) for r in state["buf"]]
        a.g = (Chain if isinstance(state["g"][0], str) else Graph).load(state["g"])
        a.book = {k: tuple(v) for k, v in state["book"].items()}
        h, w, p, t = state["monitor"]
        a.monitor.hidden, a.monitor.w, a.monitor.inv, a.monitor.updates = (
            np.array(h),
            np.array(w),
            np.array(p),
            t,
        )
        if state["pending"]:
            q = state["pending"]
            a.pending = {
                **q,
                "one": Chain.load(q["one"]),
                "trial": Chain.load(q["trial"]),
            }
        a.reserve()
        return a


def make(name, net, seed):
    if name in GROUPS[:5]:
        return Builder(name, seed)
    return old("heuristic" if name == "v09" else name, net, seed)
