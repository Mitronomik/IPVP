"""Public simulation for IPVP-D Open 11. Only the evaluator can fork sessions."""

from copy import deepcopy
import numpy as np
from agent11 import (
    OLD,
    Agent,
    PRICE,
    create,
    refit,
    rng,
    load_net,
    decide,
    heuristic,
    extend,
)
from lab10 import unit, orthogonal, response, mlp
from integrated10 import loss, resize

SEEDS = (610001, 620001, 630001)
MODES = ("stable", "gap", "backlog", "curved", "noise", "double", "mixed", "novel")
POLS = ("learned", "stop", "ask", "fit", "grow", "random", "rule", "shuffled")
MATCHED = ("small4", "large13", "scheduled", "heuristic")
N = 96


def sampler(seed):
    return load_net(OLD / "raw" / f"{seed-100000}.npz")


def world(seed, mode, train=False):
    r = rng(seed, 113)
    w = r.normal(0, 0.6, (4, 2))
    basis = orthogonal(r, 4)
    gap = {"gap": 1, "double": 2, "mixed": 1, "mixed_novel": 1}.get(mode, 0)
    x = r.normal(size=(64, 4))
    x[:, :gap] = 0
    x = unit(x) @ basis
    menu = unit(
        basis[r.permutation(np.repeat(np.arange(4), 3))] * r.choice([-1, 1], (12, 1))
        + r.normal(0, 0.055, (12, 4))
    )

    def target(z):
        out = response(z, w, mode in ("curved", "mixed"))
        if mode in ("novel", "mixed_novel"):
            out += 0.8 * np.stack(
                [
                    np.sin(5 * z[:, 1] * z[:, 3]),
                    np.tanh(5 * (z[:, 0] ** 2 - z[:, 2] ** 2)),
                ],
                1,
            )
        return out

    sd = 0.25 if mode == "noise" else 0.06

    def observe(z):
        return target(z) + r.normal(0, sd, (len(z), 2))

    y, answers = observe(x), observe(menu)
    test = unit(r.normal(size=(64 if train else 128, 4)))
    return x, y, menu, answers, (test, observe(test) if train else target(test))


def setup(seed, mode, sample, policy=None, train=False):
    x, y, menu, answers, exam = world(seed, mode, train)
    k = 3 if mode in ("backlog", "mixed", "mixed_novel") else len(x)
    m = create(seed)
    refit(m, x[:k], y[:k])
    return Agent(m, x, y, menu, sample, policy, seed), answers, exam


def forks(agent, j, answers, exam):
    vals = [loss(agent.model, *exam)]
    for action in (1, 2, 3):
        copy = deepcopy(agent)
        copy.apply(action, j, answers.__getitem__)
        vals.append(loss(copy.model, *exam))
    return np.array(vals)


def train(seed, include_mixed=False):
    sample = sampler(seed)
    r = rng(seed, 114)
    modes = r.integers(5, size=1536)
    if include_mixed:
        modes[5::6] = MODES.index("mixed")
    steps = r.integers(1, 4, size=len(modes))
    raw = []
    for i, mode in enumerate(modes):
        agent, answers, exam = setup(seed + 1 + i, MODES[mode], sample, train=True)
        for t in range(2):
            f, j = agent.inspect()
            raw.append((f, forks(agent, j, answers, exam), j))
            if t == 0:
                agent.apply(steps[i], j, answers.__getitem__)
    x, mse, queries = map(np.stack, zip(*raw))
    mu, sd = x.mean(0), np.maximum(1e-4, x.std(0))
    labels = (mse + PRICE).argmin(1)
    net = mlp((x - mu) / sd, np.eye(4)[labels], rng(seed, 115), True)
    return dict(
        **net,
        mu=mu,
        sd=sd,
        features=x,
        mse=mse,
        queries=queries,
        modes=modes,
        steps=steps,
        labels=labels,
    )


def matched(agent, answers, exam, queries, seed):
    # Refit on exactly the learner's observed data at each boundary.
    vals = []
    for mode in MATCHED:
        r = rng(seed, 112)
        m = deepcopy(agent.model)
        x, y = agent.x, agent.y
        if mode == "large13":
            for _ in range(3):
                resize(m, "add3", r)
        for j in queries:
            if j >= 0:
                x, y = np.vstack([x, agent.menu[j]]), np.vstack([y, answers[j]])
            refit(m, x, y)
            if mode == "scheduled" or (mode == "heuristic" and loss(m, x, y) > 0.09):
                extend(m, x, y, r)
                refit(m, x, y)
        vals.append([loss(m, *exam), m.core.n])
    return vals


def test_one(seed, mode, sample, policy, swap):
    original, answers, exam = setup(seed, mode, sample, policy)
    # Terminal trajectories padded with zero-cost stop and the unchanged result.
    random = rng(seed, 116).integers(4, size=3)
    path = np.zeros((len(POLS), 3, 4))
    info, alternatives, logits, weights = [], [], [], []
    for i, name in enumerate(POLS):
        agent = deepcopy(original)
        for t in range(3):
            if agent.done:
                path[i, t] = [0, -1, path[i, t - 1, 2], agent.model.core.n]
                continue
            f, j = agent.inspect()
            if name == "learned":
                a, scores = decide(policy, f)
                info.append(f)
                logits.append(scores)
                alternatives.append(forks(agent, j, answers, exam))
            elif name == "rule":
                a = heuristic(f)
            elif name == "random":
                a = int(random[t])
            elif name == "shuffled":
                a = int(swap[t])
            else:
                a = i - 1
            agent.apply(a, j, answers.__getitem__)
            path[i, t] = [
                *agent.history[-1],
                loss(agent.model, *exam),
                agent.model.core.n,
            ]
            if i == 0:
                np.testing.assert_equal(path[i, t, 2], alternatives[-1][a])
                m = agent.model.core
                weights.append(np.column_stack([m.A, m.b, m.C.T]))

    def pad(z):
        return np.pad(np.array(z), ((0, 3 - len(z)), (0, 0)), constant_values=np.nan)

    w = np.full((3, 13, 7), np.nan)
    for k, item in enumerate(weights):
        w[k, : len(item)] = item
    return dict(
        path=path,
        features=pad(info),
        scores=pad(logits),
        mse=pad(alternatives),
        weights=w,
        matched=matched(original, answers, exam, path[0, :, 1].astype(int), seed),
    )


def test(seed, policy):
    sample = sampler(seed)
    records = []
    for s in range(seed + 4000, seed + 4000 + N):
        # Cyclic permutation of learned action sequences within each stratum.
        # Obtain the last donor without giving any exam results to the agent.
        group = []
        for modes in (MODES[:5], MODES[5:]):
            donor, answers, _ = setup(s, modes[-1], sample, policy)
            swap = np.zeros(3, dtype=int)
            while not donor.done:
                swap[len(donor.history)] = decide(policy, donor.inspect()[0])[0]
                donor.step(answers.__getitem__)
            for mode in modes:
                record = test_one(s, mode, sample, policy, swap)
                swap = record["path"][0, :, 0]
                group.append(record)
        records.append(group)
    return {
        k: np.stack([[item[k] for item in group] for group in records])
        for k in records[0][0]
    }
