"""Evaluator-only Open 34 tapes.

Each parent keeps its original source tasks, routing and paired predictions.
The transfer targets, noise, contexts, votes, audits, ties and phase changes
are resampled for each (parent, split, i). Scenarios for that key share the
same underlying draws. Replicates are conditional on a parent, so aggregate
within a parent before comparing lines. Only the inherited policy charges for
calls. Never pass a Step, clean losses or role to a policy.
"""

from dataclasses import dataclass
from functools import lru_cache
from operator import index
from typing import Callable

import numpy as np

from bridge import original, trials

_SPLITS = {"train": 1, "current": 2, "old": 3, "test": 4, "probe": 5}


@dataclass(frozen=True, slots=True, eq=False)
class Step:
    desc: tuple
    k: int
    gap: float
    tie: int
    check: Callable[[int], int]
    audit: Callable[[int], int]
    feedback: np.ndarray
    clean: np.ndarray
    role: int
    t: int


def _service(a, b):
    pair = int(a), int(b)

    def read(j):
        if j not in (0, 1):
            raise ValueError("invalid address")
        return pair[index(j)]

    return read


def _key(seed, split, i):
    seed, i = index(seed), index(i)
    if seed not in original.JOBS or split not in _SPLITS or i < 0:
        raise ValueError("expected an Open 34 parent, known split and i >= 0")
    # Distinct 32-bit words for the namespace, parent and split. Open 34's
    # rng appends its own stream id (333, 343 or 344) and optional step.
    return 0x49505650 | (seed << 32) | (_SPLITS[split] << 64) | ((i + 1) << 96)


def _phases(key):
    r = original.rng(key, 344)
    cde = r.integers([64, 160, 216], [89, 185, 233])
    bad, role = r.integers(2, size=2)
    return tuple(map(int, cde)), int(bad), int(role)


def cuts(seed, split, i):
    """Evaluator only. First changed steps, indexed from zero."""
    return _phases(_key(seed, split, i))[0]


@lru_cache(maxsize=2)
def _predictions(seed):
    agent, old, _ = original.backbone(seed - 400000)
    agent.seed = seed
    words, _, layouts, *_ = original.world(seed)
    plan, _ = original.timeline(seed, 6)
    return tuple(
        original.source(seed, words, t, agent, layouts[layout], old)[2][0]
        for t, layout in enumerate(plan)
    )


@lru_cache(maxsize=2)
def _panel(seed, key):
    boundaries, bad, role = _phases(key)
    z = dict(seed=key, cuts=boundaries, bad=bad, role=role)
    rows = [trials.record(key, t, p) for t, p in enumerate(_predictions(seed))]
    fields = "ctx target tie shared fresh flip rows gap cache cal".split()
    for field, column in zip(fields, zip(*rows), strict=True):
        z[field] = np.asarray(column)
    trials.panels(z)
    return z, tuple(map(original.describe, z["rows"]))


def make_tape(seed: int, split: str, i: int, name: str) -> list[Step]:
    path = original.PATHS.index(name)
    z, descriptions = _panel(seed, _key(seed, split, i))
    tape = []
    for t, (_, x, h) in enumerate(descriptions):
        m, u, v, a, b = z["tapes"][path, t]
        tape.append(
            Step(
                (int(m), x.copy(), h.copy()),
                int(z["contexts"][path, t]),
                float(z["gap"][t]),
                int(z["tie"][t]),
                _service(u, v),
                _service(a, b),
                z["cache"][t, :2].copy(),
                z["cache"][t, 2:].copy(),
                int(z["states"][path, t, 1]),
                t,
            )
        )
    return tape
