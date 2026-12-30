"""12B: independent voluntary structural trials using the Open 11A controller."""

from copy import deepcopy
import numpy as np
from agent12 import PREV, Adaptive, GROUPS
from agent11 import load_net
from world11 import sampler, setup, loss
from lab12 import pack, stream, losses, stack

LIFE = ("stable", "noise", "curved", "mixed", "mixed_novel")
FIELDS = (
    "action",
    "original",
    "previous",
    "query",
    "before",
    "after",
    "cost",
    "width",
    "memory",
    "choice",
    "detect",
    "proposal",
    "mse",
)


def prior(seed):
    return sampler(seed - 100000), load_net(PREV / "raw" / f"policy{seed-100000}.npz")


def simulate(s, mode, sample, policy, nets):
    source, answers, exam = setup(s, mode, sample, policy)
    rows = np.full((3, 3, len(FIELDS)), np.nan)
    review = np.full((3, 3, 3, 3), np.nan)
    weights = np.full((3, 3, 13, 7), np.nan)
    end = []
    for k, group in enumerate(GROUPS):
        a = Adaptive(deepcopy(source), nets, group)
        while not a.agent.done:
            t = len(a.log)
            p = a.step(answers.__getitem__, lambda i: stream(s, mode, i))
            row = a.log[-1]
            rows[k, t] = [row.get(f, np.nan) for f in FIELDS[:-1]] + [
                loss(a.agent.model, *exam)
            ]
            if p is not None:
                review[k, t] = [p.val, losses(p.models, exam), p.scores]
            m = a.agent.model
            weights[k, t, : m.core.n] = pack(m)
        end.append(
            [
                loss(a.agent.model, *exam),
                a.cost,
                a.trials,
                len(a.agent.x),
                a.agent.model.core.n,
            ]
        )
    return dict(rows=rows, review=review, weights=weights, end=np.array(end))


def run_b(seed, nets):
    sample, policy = prior(seed)
    return stack(
        [
            stack([simulate(s, m, sample, policy, nets) for m in LIFE])
            for s in range(seed + 6000, seed + 6064)
        ]
    )
