"""IPVP-D v0.3. No world type or examiner inside this module."""

from pathlib import Path
import sys
from copy import deepcopy
import numpy as np

PREV = Path(__file__).resolve().parents[1] / "D-open-11-20261228"
sys.path.append(str(PREV))
from agent11 import Agent, output, refit, extend, decide, hidden, PRICE, KEYS  # noqa: E402
from experiment import Adam  # noqa: E402

OPTIONS = ("restore", "keep", "repair")
FEES = PRICE.copy()
FEES[3] += 0.016


def gradients(m, x, y):
    """d MSE / d(A_new,b_new,C_all), for the single-step zero-recurrence model."""
    h = hidden(m, x)
    e = h @ m.core.C.T - y
    dy = 2 * e / e.size
    dh = (dy @ m.core.C[:, -3:]) * (1 - h[:, -3:] ** 2)
    return [dh.T @ x, dh.sum(0), dy.T @ h], float(np.mean(e**2))


def repair(m, x, y):
    c = m.core
    optimizer = Adam([c.A[-3:], c.b[-3:], c.C], 0.02)
    curve = []
    for _ in range(24):
        g, mse = gradients(m, x, y)
        optimizer.step(g)
        curve.append(mse)
    refit(m, x, y)
    return np.array(curve)


def compare(models, x, y, u, v):
    """Review only pre-assimilation predictions on observations already received."""
    train = np.array([np.mean((output(m, x) - y) ** 2) for m in models])
    pred = np.stack([output(m, u) for m in models])
    sq = ((pred - v) ** 2).mean(-1)
    val = sq.mean(1)
    f = [
        *np.log(train + 1e-7),
        *np.log(val + 1e-7),
        np.linalg.eigvalsh(x.T @ x)[0] / len(x),
        models[0].core.n,
    ]
    for i, j in [(0, 1), (0, 2), (1, 2)]:
        diff = sq[i] - sq[j]
        f.extend(
            [
                np.log((val[i] + 1e-7) / (val[j] + 1e-7)),
                diff.mean() / (diff.std() + 1e-7),
                np.mean(diff > 0),
                np.mean((pred[i] - pred[j]) ** 2) / (val[i] + val[j] + 1e-7),
            ]
        )
    return np.array(f), val


def load_review(path):
    with np.load(path, allow_pickle=False) as z:
        return [{k: z[p + k] for k in KEYS} for p in ("detect_", "choose_")]


class Probe:
    """Snapshot, physical expansion, gradient repair and review on new responses."""

    def __init__(self, agent):
        self.saved = deepcopy(agent.model)
        base = deepcopy(self.saved)
        refit(base, agent.x, agent.y)
        grown = deepcopy(base)
        extend(grown, agent.x, agent.y, agent.r)
        refit(grown, agent.x, agent.y)
        repaired = deepcopy(grown)
        self.trace = repair(repaired, agent.x, agent.y)
        self.models = [base, grown, repaired]

    def evaluate(self, agent, u, v, nets):
        self.f, self.val = compare(self.models, agent.x, agent.y, u, v)
        self.detect, self.binary = decide(nets[0], self.f)
        self.choice, self.scores = decide(nets[1], self.f)

    def commit(self, agent, u, v, choice):
        if choice not in range(3):
            raise ValueError("unknown review decision")
        agent.model = deepcopy(self.saved if choice == 0 else self.models[choice])
        agent.x = np.vstack((agent.x, u))
        agent.y = np.vstack((agent.y, v))
        refit(agent.model, agent.x, agent.y)


GROUPS = ("keep", "review", "adaptive")


class Adaptive:
    """Wrap the Open 11 controller. A sensor is called only on ask or growth."""

    def __init__(self, agent, nets, group="adaptive"):
        if group not in GROUPS:
            raise ValueError(group)
        self.agent, self.nets, self.group = agent, nets, group
        self.bias = 0.0
        self.cost = 0.0
        self.trials = 0
        self.last = -1
        self.log = []

    def step(self, sensor, review_sensor):
        obj = self.agent
        f, j = obj.inspect()
        original, scores = decide(obj.policy, f)
        adjusted = scores.copy()
        adjusted[3] += self.bias
        action = int(adjusted.argmax())
        row = dict(
            action=action,
            original=original,
            before=self.bias,
            previous=self.last,
            scores=scores.tolist(),
            query=j if action == 1 else -1,
        )
        probe = None
        if action != 3:
            obj.apply(action, j, sensor)
        else:
            probe = Probe(obj)
            u, v = review_sensor(self.trials)
            if (
                u.shape != (16, 4)
                or v.shape != (16, 2)
                or not np.isfinite(u).all()
                or not np.isfinite(v).all()
            ):
                raise ValueError("bad review")
            probe.evaluate(obj, u, v, self.nets)
            choice = 1 if self.group == "keep" else probe.choice
            probe.commit(obj, u, v, choice)
            obj.history.append((3, -1))
            self.last = int(probe.val[1] < probe.val[0])
            self.trials += 1
            if self.group == "adaptive":
                self.bias += 4 * (self.last - 1 / (1 + np.exp(-self.bias)))
            row.update(
                choice=choice,
                detect=probe.detect,
                proposal=probe.choice,
                validation=probe.val.tolist(),
                review_scores=probe.scores.tolist(),
            )
        self.cost += float(FEES[action])
        row.update(
            after=self.bias, cost=self.cost, width=obj.model.core.n, memory=len(obj.x)
        )
        self.log.append(row)
        assert obj.model.core.n <= 13 and len(obj.x) <= 112
        return probe

    def state(self):
        return dict(
            agent=self.agent.state(),
            group=self.group,
            bias=self.bias,
            cost=self.cost,
            trials=self.trials,
            last=self.last,
            log=deepcopy(self.log),
        )

    @classmethod
    def restore(cls, s, sample, policy, nets):
        obj = cls(Agent.restore(s["agent"], sample, policy), nets, s["group"])
        for k in ("bias", "cost", "trials", "last", "log"):
            setattr(obj, k, deepcopy(s[k]))
        return obj
