"""Private simulator and replay of the exact pre-transition libraries of v0.10."""

import json
import numpy as np
from agent20 import PREV, rng
from agent19 import Builder, draw_word
from world19 import World, mean, unit

SEEDS = (1510001, 1520001, 1530001)
TRAIN = 120
TEST = 72
KINDS = ("single", "pair", "absent", "noise")


def book(s, i):
    with np.load(PREV / f"raw/mixed{s-100000}.npz") as f:
        return json.loads(f[f"{i}_bank"].tobytes())["0"][0]


def stream(seed, words):
    split = np.array_split(rng(seed, 502).permutation(len(words)), 2)
    kinds = np.r_[
        rng(seed, 503).permutation(np.repeat([0, 1], 60)),
        rng(seed, 504).permutation(np.repeat(range(4), [24, 24, 12, 12])),
    ]
    for t, kind in enumerate(kinds):
        r = rng(seed, 505, t)
        if kind == 0:
            seq = [r.choice(words)]
        elif kind == 1:
            if t < TRAIN:
                ids = r.choice(split[r.integers(2)], 2, replace=False)
            else:
                ids = [r.choice(q) for q in split]
            seq = [words[j] for j in ids]
        elif kind == 2:
            w = draw_word(r, 3)
            while w in words:
                w = draw_word(r, 3)
            seq = [w]
        else:
            seq = []
        keys = [(str(w), int(r.integers(4))) for w in seq]
        x = r.uniform(-1, 1, (192, 4))
        target = (
            np.tanh(0.3 * x) @ r.normal(0, 0.27, (4, 2)) if keys else np.zeros((192, 2))
        )
        for w, j in keys:
            mat = np.stack(
                [unit(r, 2) * (0.2 if k < len(w) - 1 else 1.0) for k in range(len(w))]
            )
            target += mean(x, w, j, np.zeros((4, 2)), mat)
        y = target[:64] + r.normal(0, 0.06 if keys else 0.45, (64, 2))
        yield int(kind), keys, x, y, target[64:]


def history(s, i):
    seed = s - 100000 + 100 + i
    world = World(seed)
    agent = Builder("library", seed)
    for j in range(12, 20):
        start = int(world.cuts[j])
        while agent.t < start:
            agent.step(world.x[agent.t], world.y[agent.t])
        words = agent.rank()
        x = rng(seed, 414, j).uniform(-1, 1, (256, 4))
        keys = [world.rules[j][:2]]
        target = mean(x, *world.rules[j])
        yield (
            words,
            keys,
            world.x[start : start + 32],
            world.y[start : start + 32],
            x,
            target,
        )
