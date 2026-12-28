"""13B. Agents receive observations only. Evaluation and ablations run outside."""

import numpy as np
from agent13 import Developer, POLICIES, mse, PRICE, rng
from lab13 import MODES, source, descriptors, data

FIELDS = (
    "action",
    "veto",
    "mse",
    "old",
    "J",
    "units",
    "depth",
    "modules",
    "links",
    "params",
    "probes",
)


def setup(seed, family, net, policy):
    kind = int(rng(seed, 140).integers(2, 4))
    memory = source(seed, family, kind)
    x, y = data(seed, family, 1, 224)
    agent = Developer(x[:48], y[:48], descriptors(seed)[0], memory, net, policy, seed)
    exam = (x[96:], data(seed, family, 1, 224, clean=True)[1][96:])
    return agent, [(x[48:72], y[48:72]), (x[72:96], y[72:96])], exam


def life(seed, family, net, policy):
    a, chunks, exam = setup(seed, family, net, policy)
    rows = []
    scores = []
    weights = []
    for u, v in chunks:
        old = a.step(u, v)
        m = a.graph
        h = a.history[-1]
        e = mse(m, *exam)
        rows.append(
            [
                h["action"],
                h["veto"],
                e,
                mse(old, *exam),
                e + PRICE * len(m.blocks),
                *m.shape(),
                a.probes,
            ]
        )
        scores.append([np.nan if v is None else v for v in h["scores"]])
        if policy == "agent":
            flat = np.concatenate([w.ravel() for _, w in m.blocks] + [m.c.ravel()])
            weights.append(np.pad(flat, (0, 96 - len(flat)), constant_values=np.nan))
    off = np.full(2, np.nan)
    for i in range(len(m.blocks)):
        off[i] = np.mean((m.predict(exam[0], off=i) - exam[1]) ** 2)
    return rows, scores, off, weights, [a.memory["kind"], a.memory["gap"]]


def run_b(seed, net):
    out = []
    for s in range(seed + 6000, seed + 6064):
        worlds = []
        for i in range(len(MODES)):
            batch = [life(s, i, net, p) for p in POLICIES]
            rows, scores, off, weights, prior = zip(*batch)
            worlds.append((rows, scores, off, weights[0], prior[0]))
        out.append(worlds)
    return {
        name: np.array([[w[j] for w in group] for group in out])
        for j, name in enumerate(("rows", "scores", "off", "weights", "prior"))
    }
