"""IPVP-D 0.8. The only stream inputs are a command and its observed response."""

from pathlib import Path
import sys
import numpy as np

PREV = Path(__file__).resolve().parents[1] / "D-open-16-20261228"
sys.path.append(str(PREV))
from agent16 import (  # noqa: E402
    Agent,
    Graph,
    BASE,
    rng as rng,
    forward_cost,
    waves,
    loss,
    interaction,
    Exhausted,
)

GROUPS = (
    "online",
    "frozen",
    "shuffled",
    "heuristic",
    "v07",
    "whole",
    "scratch",
    "small",
    "large",
    "scheduled",
)
ACTIONS = ("restore", "combine", "repair", "scratch", "layer")
RATE = 180000
SPACE = 12000
HORIZON = 6
D = 12
H = 16


class Judge:
    """Shared scorer. Predict centered log losses relative to a fixed starting score."""

    def __init__(self, seed):
        self.a = rng(seed, 211).normal(0, 1 / np.sqrt(D), (D, H))
        self.v = np.zeros(H)
        self.steps = 0

    def scores(self, f, base):
        return base + np.tanh(f @ self.a) @ self.v

    def learn(self, f, base, err, rate):
        z = np.tanh(f @ self.a)
        d = base + z @ self.v - np.log(err + 0.001)
        grad = np.clip(d - d.mean(), -2.0, 2.0) / len(d)
        dv = z.T @ grad
        da = f.T @ ((grad[:, None] * self.v) * (1 - z * z))
        self.a -= rate * da
        self.v -= rate * dv
        self.steps += 1

    def vector(self):
        return np.r_[self.a.ravel(), self.v]


def design(x, g):
    z = waves(x, g.keys).reshape(len(x), len(g.keys), 2)
    h = [BASE.features(x), z.reshape(len(x), -1)]
    if g.edge:
        h.append(interaction(z, g.edge))
    return np.column_stack(h)


class Adaptive(Agent):
    def __init__(self, policy, net, seed, rate=RATE, space=SPACE):
        if policy not in GROUPS[:4]:
            raise ValueError(policy)
        super().__init__("no_link", net, rate, space)
        self.policy = policy
        self.seed = seed
        self.judge = Judge(seed)
        self.pending = None
        self.reserve()

    def storage(self):
        if not hasattr(self, "judge"):
            return super().storage()
        extra = D * H + H + 8
        if self.pending is not None:
            extra += 6 + sum(g.cost() + D + 4 for g in self.pending["graphs"])
        return super().storage() + extra

    def menu(self, x, y):
        # v0.7 with its historical priority switched off for this proposal only.
        bank = self.bank
        try:
            self.bank = []
            fresh = self.route(x, y)
        finally:
            self.bank = bank
        candidates = {3: (fresh, fresh.width)}
        if bank:
            self.pay(sum(forward_cost(len(x), g.width) for _, g in bank))
            _, s, g = min((loss(g.predict(x), y), s, g) for s, g in bank)
            candidates[0] = (Graph(g.keys, g.w.copy(), (s,) * len(g.keys), g.edge), 0)
            mix = self.route(x, y)
            if len(set(mix.src) - {0}) >= 2:
                candidates[1] = (mix, mix.width - 2 * sum(bool(t) for t in mix.src))
            best = float("inf")
            self.pay(forward_cost(len(x), g.width))
            h = design(x, g)
            residual = y - h @ g.w
            for i, k in enumerate(g.keys):
                sl = slice(4 + 2 * i, 6 + 2 * i)
                goal = residual + h[:, sl] @ g.w[sl]
                w = self.least(h[:, sl], goal)
                err = loss(h[:, sl] @ w, goal)
                if err < best:
                    best = err
                    mat = g.w.copy()
                    mat[sl] = w
                    src = tuple(0 if q == i else s for q in range(len(g.keys)))
                    candidates[2] = (Graph(g.keys, mat, src, g.edge), 2)
        # One extra nonlinear layer with four product units.
        if len(fresh.keys) > 1:
            self.pay(forward_cost(len(x), fresh.width))
            h = design(x, fresh)
            z = h[:, 4:].reshape(len(x), -1, 2)
            best = float("inf")
            for i, k in enumerate(fresh.keys):
                for j, q in enumerate(fresh.keys[:i]):
                    if q % 2 == k % 2:
                        continue
                    self.pay(4 * len(x))
                    d = np.column_stack([h, interaction(z, (j, i))])
                    w = self.least(d, y)
                    err = loss(d @ w, y)
                    if err < best:
                        candidates[4] = (
                            Graph(fresh.keys, w, fresh.src, (j, i)),
                            len(w),
                        )
                        best = err
        return candidates

    @staticmethod
    def prior(raw, ratio):
        return raw + 0.5 * ratio

    def adapt(self):
        data = np.asarray(self.buf)
        x, y = data[:, :4], data[:, 4:]
        n = len(x)
        options = self.menu(x, y)
        ids = sorted(options)
        graphs = [options[k][0] for k in ids]
        self.pay(sum(forward_cost(n, g.width) for g in graphs))
        train = np.array([loss(g.predict(x), y) for g in graphs])
        dof = np.array([options[k][1] for k in ids], float)
        ratio = dof / n
        raw = np.log(train + 0.001)
        base = self.prior(raw, ratio)
        f = np.column_stack(
            [
                np.eye(5)[ids],
                np.ones(len(ids)),
                ratio,
                ratio**2,
                raw / 5,
                (raw - raw.min()) / 5,
                np.full(len(ids), 12 / n),
                np.array(
                    [sum(bool(s) for s in g.src) / max(len(g.keys), 1) for g in graphs]
                ),
            ]
        )
        self.pay(len(ids) * (4 * D * H + 6 * H + 50))
        scores = self.judge.scores(f, base)
        if self.policy == "heuristic":
            scores = raw - 2 * np.log(np.maximum(0.1, 1 - ratio))
        chosen = int(np.argmin(scores))
        if self.pending is not None:
            raise RuntimeError("shadow overlap")
        # Pay for all six future comparisons in advance, with identical accounting
        # for frozen and shuffled controls.
        self.pay(HORIZON * sum(forward_cost(1, g.width) for g in graphs))
        self.pending = dict(
            t=self.t,
            ids=ids,
            graphs=graphs,
            features=f,
            base=base,
            errors=np.zeros(len(ids)),
            chosen=chosen,
            initial=int(base.argmin()),
            count=0,
        )
        if self.storage() + graphs[chosen].cost() - self.g.cost() > self.space:
            self.pending = None
            raise Exhausted
        return graphs[chosen]

    def step(self, x, y):
        p = self.pending
        # The deployed graph also belongs to this set. No member changes before scoring.
        forecasts = (
            None
            if p is None
            else np.stack([g.predict(x[None])[0] for g in p["graphs"]])
        )
        # Advance the actual predictor first. If the sixth answer triggers a new
        # selection, it uses the previous judge. Update that judge after selection.
        done = None
        if p is not None and p["count"] == HORIZON - 1:
            self.pending = None
        pred, event = super().step(x, y)
        if p is not None:
            p["errors"] += np.mean((forecasts - y) ** 2, axis=1)
            p["count"] += 1
            if p["count"] == HORIZON:
                actual = p["errors"] / HORIZON
                target = actual
                if self.policy == "shuffled":
                    target = rng(self.seed, 212, self.judge.steps).permutation(actual)
                self.judge.learn(
                    p["features"],
                    p["base"],
                    target,
                    0.065 if self.policy in ("online", "shuffled") else 0.0,
                )
                done = (p["t"], p["ids"], p["chosen"], p["initial"], actual)
        return pred, event, done

    def state(self):
        out = super().state()
        out["judge"] = [self.judge.a.tolist(), self.judge.v.tolist(), self.judge.steps]
        p = self.pending
        if p is not None:
            out["pending"] = {
                **p,
                "graphs": [g.dump() for g in p["graphs"]],
                **{k: p[k].tolist() for k in ("base", "features", "errors")},
            }
        return out

    @classmethod
    def load(cls, state, net):
        obj = cls(state["policy"], net, state["seed"], state["rate"], state["space"])
        for k, v in state.items():
            if k not in ("buf", "g", "bank", "pending", "judge"):
                setattr(obj, k, list(v) if k == "err" else v)
        obj.g = Graph.load(state["g"])
        obj.bank = [(s, Graph.load(g)) for s, g in state["bank"]]
        obj.buf = [np.array(r) for r in state["buf"]]
        a, v, t = state["judge"]
        obj.judge.a, obj.judge.v, obj.judge.steps = np.array(a), np.array(v), t
        p = state["pending"]
        if p is not None:
            obj.pending = {
                **p,
                "graphs": [Graph.load(g) for g in p["graphs"]],
                **{k: np.array(p[k]) for k in ("base", "features", "errors")},
            }
        obj.reserve()
        return obj


def make(name, net, seed):
    if name in GROUPS[:4]:
        return Adaptive(name, net, seed)
    return Agent("learned" if name == "v07" else name, net, RATE, SPACE)
