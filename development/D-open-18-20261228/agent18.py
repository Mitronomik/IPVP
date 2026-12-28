"""IPVP-D 0.9. Only observed responses can update the search monitor."""

from pathlib import Path
import sys
import numpy as np

PREV = Path(__file__).resolve().parents[1] / "D-open-17-20261228"
sys.path.append(str(PREV))
from agent17 import (  # noqa: E402
    Agent,
    Graph,
    design,
    forward_cost,
    waves,
    loss,
    rng,
    RATE,
    SPACE,
    HORIZON,
    Exhausted,
)
from strong17 import Strong  # noqa: E402
from repair17 import Broad  # noqa: E402
from agent16 import solve  # noqa: E402
from agent15 import fit_cost  # noqa: E402

GROUPS = (
    "learn",
    "narrow",
    "full",
    "frozen",
    "shuffled",
    "heuristic",
    "broad08",
    "small",
    "large",
    "scheduled",
)
D, H = 13, 24


class Monitor:
    """Online random-feature neural regressor. Recursive ridge on paid observations."""

    def __init__(self, seed):
        self.hidden = rng(seed, 311).normal(0, 0.55, (D, H))
        self.w = np.zeros(H)
        self.inv = np.eye(H) * 0.5
        self.updates = 0

    def project(self, f):
        return np.tanh(f @ self.hidden)

    def update(self, z, gain):
        h = self.inv @ z
        k = h / (1 + z @ h)
        self.w += k * (np.clip(gain, -0.25, 0.25) - z @ self.w)
        self.inv -= np.outer(k, h)
        self.updates += 1


def price(n, bank, limit):
    count = sum(len(g.keys) for _, g in bank)
    swaps = sum(len(g.keys) for _, g in bank if not g.edge)
    return (
        sum(forward_cost(n, g.width) for _, g in bank)
        + 20 * n * limit
        + (count + swaps) * (fit_cost(n, 2) + forward_cost(n, 2) + 8 * n)
        + 8 * n * limit * swaps
    )


def expand(x, y, bank, limit):
    """Edit a single block of any graph. Also propose a replacement key per additive block."""
    choices = []
    goals = []
    z = waves(x, range(limit)).reshape(len(x), limit, 2)
    for s, g in bank:
        h = design(x, g)
        resid = y - h @ g.w
        for i, k in enumerate(g.keys):
            sl = slice(4 + 2 * i, 6 + 2 * i)
            choices.append((s, g, i, k))
            goals.append(resid + h[:, sl] @ g.w[sl])
    if not choices:
        return None
    target = np.stack(goals)
    # The archive can contain frequencies outside the current search prefix.
    current = np.stack(
        [z[:, k] if k < limit else waves(x, [k]) for _, _, _, k in choices]
    )
    idx = [
        j
        for j, (_, g, _, _) in enumerate(choices)
        if not g.edge and len(g.keys) < limit
    ]
    if idx:
        part = target[idx]
        corr = z.reshape(len(x), -1).T @ part
        power = (corr**2).reshape(len(idx), limit, 4).sum(2)
        for j, q in enumerate(idx):
            power[j, list(k for k in choices[q][1].keys if k < limit)] = -1
        new = power.argmax(1)
        current = np.concatenate((current, z[:, new, :].transpose(1, 0, 2)))
        target = np.concatenate((target, part))
        choices.extend([(*choices[q][:3], int(k)) for q, k in zip(idx, new)])
    w = solve(current, target)
    errs = np.mean((current @ w - target) ** 2, axis=(1, 2))
    j = int(errs.argmin())
    s, g, i, k = choices[j]
    keys = list(g.keys)
    op = 5 if keys[i] == k else 6
    keys[i] = k
    mat = g.w.copy()
    mat[4 + 2 * i : 6 + 2 * i] = w[j]
    src = tuple(0 if i == q else s for q in range(len(keys)))
    return Graph(tuple(keys), mat, src, g.edge), op, float(errs[j])


def score(e, p, n):
    return float(np.log(e + 0.001) - 2 * np.log(max(0.1, 1 - p / n)))


def extended(x, y, bank, limit, short, act, base):
    alt = expand(x, y, bank, limit)
    if alt is not None and score(alt[2], 2, len(x)) < base - 1e-10:
        return alt[:2]
    return short, act


class Search(Strong):
    def __init__(self, rule, net, seed, rate=RATE, space=SPACE):
        if rule not in GROUPS[:6]:
            raise ValueError(rule)
        super().__init__("frozen", net, seed, rate, space)
        self.rule = rule
        self.monitor = Monitor(seed)
        self.probe = None
        self.reserve()

    def storage(self):
        cost = super().storage()
        if hasattr(self, "monitor"):
            cost += D * H + H + H * H + 8
            if self.probe is not None:
                cost += H + 7 + sum(g.cost() for g in self.probe["pair"])
        return cost

    def choose(self, audit, estimate, fee, best):
        initial = audit
        opening = {
            "learn": audit or estimate > fee,
            "full": True,
            "narrow": False,
            "frozen": initial,
            "shuffled": audit or estimate > fee,
            "heuristic": best > np.log(0.035),
        }[self.rule]
        return opening, initial

    def adapt(self):
        data = np.asarray(self.buf)
        x, y = data[:, :4], data[:, 4:]
        n = len(x)
        opts = self.menu(x, y)
        self.pay(sum(forward_cost(n, g.width) for g, _ in opts.values()))
        err = {k: loss(g.predict(x), y) for k, (g, _) in opts.items()}
        costs = {k: score(err[k], p, n) for k, (_, p) in opts.items()}
        act = min(sorted(costs), key=costs.get)
        best = costs[act]
        short = opts[act][0]
        if len(self.bank) < 2:
            self.event = (act, act, False, False, 0.0, 0.0, False, 0, 0.0, None)
            return short
        limit = max(16, 2 * ((self.age + 7) // 8))
        charge = price(n, self.bank, limit)
        fee = 0.25 * charge / (self.rate * HORIZON)
        self.pay(2 * D * H + 4 * H + 128)
        f = np.r_[
            1.0,
            12 / n,
            opts[act][1] / n,
            np.clip((best + 3) / 3, -1, 1),
            np.clip((np.log(err[3] + 0.001) + 3) / 3, -1, 1),
            min(1.0, err[0]),
            min(1.0, err.get(2, 1.0)),
            float(1 in opts),
            np.eye(5)[act],
        ]
        z = self.monitor.project(f)
        estimate = float(z @ self.monitor.w)
        audit = bool(rng(self.seed, 312, self.t).random() < 0.16)
        opening, initial = self.choose(audit, estimate, fee, best)
        chosen, op = short, act
        if opening:
            try:
                self.pay(charge)
                chosen, op = extended(x, y, self.bank, limit, short, act, best)
                self.pay(
                    HORIZON
                    * (forward_cost(1, short.width) + forward_cost(1, chosen.width))
                    + 4 * H * H
                    + 8 * H
                )
                if self.probe is not None:
                    raise RuntimeError("overlapping evidence")
                self.probe = dict(
                    t=self.t, pair=(short, chosen), z=z, total=np.zeros(2), n=0
                )
                if self.storage() + chosen.cost() - self.g.cost() > self.space:
                    self.probe = None
                    raise Exhausted
            except Exhausted:
                self.skips += 1
                chosen, op = short, act
                opening = False
        self.event = (
            act,
            op,
            bool(opening),
            initial,
            estimate,
            fee,
            True,
            charge,
            best,
            short,
        )
        return chosen

    def step(self, x, y):
        # The deployed graph is fixed before this feedback. Only later edits depend on it.
        done = None
        p = self.probe
        if p is not None:
            preds = np.stack([g.predict(x[None])[0] for g in p["pair"]])
            p["total"] += np.mean((preds - y) ** 2, axis=1)
            p["n"] += 1
            if p["n"] == HORIZON:
                raw = float((p["total"][0] - p["total"][1]) / HORIZON)
                target = raw
                if (
                    self.rule == "shuffled"
                    and rng(self.seed, 313, p["t"]).random() < 0.5
                ):
                    target = -raw
                if self.rule in ("learn", "shuffled"):
                    self.monitor.update(p["z"], target)
                done = (p["t"], raw, target)
                self.probe = None
        self.event = None
        pred, ev = Agent.step(self, x, y)
        result = self.event
        self.event = None
        return pred, ev, result, done

    def state(self):
        out = super().state()
        m = self.monitor
        out["monitor"] = [m.hidden.tolist(), m.w.tolist(), m.inv.tolist(), m.updates]
        p = self.probe
        if p is not None:
            out["probe"] = {
                **p,
                "pair": [g.dump() for g in p["pair"]],
                "total": p["total"].tolist(),
                "z": p["z"].tolist(),
            }
        return out

    @classmethod
    def load(cls, state, net):
        obj = cls(state["rule"], net, state["seed"], state["rate"], state["space"])
        for k, v in state.items():
            if k not in ("buf", "g", "bank", "monitor", "probe", "judge"):
                setattr(obj, k, list(v) if k == "err" else v)
        obj.g = Graph.load(state["g"])
        obj.bank = [(s, Graph.load(g)) for s, g in state["bank"]]
        obj.buf = [np.array(r) for r in state["buf"]]
        h, w, v, t = state["monitor"]
        obj.monitor.hidden, obj.monitor.w, obj.monitor.inv, obj.monitor.updates = (
            np.array(h),
            np.array(w),
            np.array(v),
            t,
        )
        p = state["probe"]
        if p is not None:
            obj.probe = {
                **p,
                "pair": tuple(Graph.load(g) for g in p["pair"]),
                "total": np.array(p["total"]),
                "z": np.array(p["z"]),
            }
        obj.reserve()
        return obj


def make(name, net, seed):
    if name in GROUPS[:6]:
        return Search(name, net, seed)
    if name == "broad08":
        return Broad("frozen", net, seed)
    return Agent(name, net, RATE, SPACE)
