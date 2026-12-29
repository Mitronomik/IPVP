"""IPVP-D 0.17. Compare observed consequences of two interventions."""

import sys
from pathlib import Path
import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1] / "D-open-25-20261229"))
from agent25 import Agent, initialize, fit, rng, values, CAP, known  # noqa: E402,F401
from trial25 import stream, world, Task, damage, advance, save, PATHS, STEPS, HORIZON  # noqa: E402,F401

METHODS = ("self", "random", "sign", "v16", "initial", "wait")
SEEDS = (2110101, 2120101, 2130101)
JOBS = [s + i for s in SEEDS for i in range(10)]


class Player(Agent):
    """Override a single choice for a simulated intervention, then resume normally."""

    def decide(self, context, u):
        if getattr(self, "force", None) is None:
            return super().decide(context, u)
        k = self.force
        self.force = None
        if k not in context[1]:
            raise ValueError("unavailable action")
        return k


def learn(start, x, arms, target, steps):
    """Fit either one cost or a paired difference with a shared two-layer network."""
    w = [p.copy() for p in start]
    m = [np.zeros_like(p) for p in w]
    v = [np.zeros_like(p) for p in w]
    rows = np.arange(len(x))
    if not len(rows):
        return w, np.full(steps, np.nan)
    loss = []
    for epoch in range(1, steps + 1):
        h = np.tanh(x @ w[0] + w[1])
        pred = h @ w[2] + w[3]
        err = pred[rows, arms[:, 0]] - target
        if arms.shape[1] == 2:
            err -= pred[rows, arms[:, 1]]
        loss.append(np.mean(err**2))
        d = np.zeros_like(pred)
        d[rows, arms[:, 0]] = 2 * err / len(rows)
        if arms.shape[1] == 2:
            d[rows, arms[:, 1]] = -2 * err / len(rows)
        back = (d @ w[2].T) * (1 - h * h)
        for i, g in enumerate((x.T @ back, back.sum(0), h.T @ d, d.sum(0))):
            m[i] = 0.9 * m[i] + 0.1 * g
            v[i] = 0.999 * v[i] + 0.001 * g * g
            w[i] -= (
                0.008
                * (m[i] / (1 - 0.9**epoch))
                / (np.sqrt(v[i] / (1 - 0.999**epoch)) + 1e-8)
            )
    return w, np.array(loss)


def observed(a, task, layout, coins):
    move = a.choose(task.query, *coins)
    assert move[0] != move[1] and len(a.maps) <= CAP
    err = [task.read(layout[k])[0] for k in move[:2]]
    a.observe(err, task.base)
    return move, min(1.0, err[0] / max(0.01, task.base))


def pack(z, key, w):
    for i, p in enumerate(w):
        z[key + str(i)] = p.copy()


def load(z, key):
    return [z[key + str(i)].copy() for i in range(4)]


def continuation(snapshot, w, action, t, tasks, layouts, indices, coins):
    a = snapshot.fork(lock=False)
    a.method = "long" if w is not None else "explore"
    a.weights = w
    a.force = int(action)
    seq = []
    cost = []
    for k in range(t, t + HORIZON):
        move, y = observed(a, tasks[indices[k]], layouts[k], coins[k])
        seq.append(move)
        cost.append(y)
    assert seq[0][3] == action and a.force is None
    return np.array(seq, np.int8), np.mean(cost)


def train(seed, z):
    source = seed + 700000
    words = world(source)[0]
    tasks = [Task(source, t, words) for t in range(240)]
    uniform = np.empty((36, STEPS, 4), np.int8)
    logs = np.full((24, 2, 2, 2, 48, 4), -2, np.int8)
    starts = np.full((24, 2), -1, np.int16)
    labels = np.full((24, 2, 2, 2), np.nan)
    pairs = []
    xs = []
    acts = []
    targets = []
    for i in range(36):
        a = Player(seed, "explore")
        layouts, indices, coins = stream(seed, i)
        slots = [None, None]
        costs = []
        selected = []
        for t, k in enumerate(indices):
            task = tasks[k]
            if (
                i >= 12
                and t < 128
                and slots[t // 64] is None
                and a.info(task.query) is not None
            ):
                slots[t // 64] = (t, a.fork(lock=False))
            move, cost = observed(a, task, layouts[t], coins[t])
            uniform[i, t] = move
            costs.append(cost)
            if move[3] >= 0 and t + 48 <= STEPS:
                xs.append(a.context[0])
                acts.append(move[3])
                selected.append(t)
        target = np.array(costs)
        targets.extend(target[t : t + 48].mean() for t in selected)
        if i == 11:
            w = initialize(seed)
            w[-1][:] = np.mean(targets)
            initial, z["warm_curve"] = learn(
                w, np.array(xs), np.array(acts)[:, None], np.array(targets), 50
            )
            current = [initial, initial, initial]
            z["warm_n"] = len(targets)
        if i < 12:
            continue
        # The paired arms only see the first 128 exploratory steps and the
        # observations of their own continuations. The rest is for v16 alone.
        for j in range(2):
            snapshot = slots[j] or slots[1 - j]
            if snapshot is None:
                # The remaining uniform log supplies the unused exploration budget.
                continue
            t, a0 = snapshot
            starts[i - 12, j] = t
            x, valid, *_ = a0.info(tasks[indices[t]].query)
            options = rng(seed, 261, i, j).choice(valid, 2, replace=False)
            for u, policy in enumerate((current[0], None)):
                for p, op in enumerate(options):
                    logs[i - 12, j, u, p], labels[i - 12, j, u, p] = continuation(
                        a0, policy, op, t, tasks, layouts, indices, coins
                    )
            pairs.append(
                (
                    x,
                    options,
                    labels[i - 12, j].copy(),
                    int(rng(seed, 262, i, j).choice([-1, 1])),
                )
            )
        if i in (23, 35):
            round_id = int(i == 35)
            z[f"n{round_id}"] = len(pairs)
            if pairs:
                x, arms, ret, sign = map(np.array, zip(*pairs))
                diff = ret[:, :, 0] - ret[:, :, 1]
                for m, y in enumerate((diff[:, 0], diff[:, 1], sign * diff[:, 0])):
                    current[m], z[f"curve{round_id}_{m}"] = learn(
                        current[m], x, arms, y, 25
                    )
            for m, model in enumerate(current):
                pack(z, f"round{round_id}_{m}_", model)
            pairs = []
    v16, z["v16_curve"] = fit(seed, np.array(xs), np.array(acts), np.array(targets))
    pack(z, "initial", initial)
    pack(z, "v16", v16)
    z.update(
        train_words=np.array(words),
        train_obs=np.array([[task.query, task.base] for task in tasks]),
        train_seen=np.array(
            [[task.cache.get(k, [np.nan])[0] for k in range(6)] for task in tasks]
        ),
        uniform=uniform,
        paired=logs,
        starts=starts,
        labels=labels,
        v16_n=len(targets),
    )
    return current + [v16, initial]
