"""Coupled potential readings. Only the simulator and scorer have the key."""

import sys
from pathlib import Path
import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1] / "D-open-05-20261228"))
from sources import rng, encode
from doubt import learn

MODES = ("stable", "swap", "transfer", "silent")
SEEDS = (155001, 165001)
N = 96
T = 224


def material(r, t):
    e = r.random((48 + t, 6)) < 1 / 6
    for j in range(6):
        e[:48, j] = r.permutation(48) < 8
    truth = r.integers(2, size=48 + t, dtype=np.uint8)
    return encode(e, truth), truth, r.permutation(5)


def mask(ids):
    return np.isin(np.arange(5), ids)


def render(values, free):
    return np.column_stack((values[:, 0], np.where(free, values[:, 1:], values[:, :1])))


def exam(seed):
    r = rng(seed, 6)
    values, y, order = material(r, T)
    s = int(r.integers(48, 73))
    hit = slice(48 + s, 48 + s + 80)
    dep_noise = r.random((80, 5)) < 0.1
    roles = []
    reports = []
    for mode, idx in zip(MODES, ([0, 1], [2, 3], [0, 2], [0, 1, 2])):
        independent = np.tile(mask(order[:2]), (48 + T, 1))
        independent[hit] = mask(order[idx])
        free = independent.copy()
        if mode == "transfer":
            free[hit] |= dep_noise
        reports.append(render(values, free))
        roles.append(independent)
    return np.array(reports), y, np.array(roles), s


def past(seed, t, p):
    r = rng(seed, 7)
    values, _, order = material(r, t)
    initial = np.tile(mask(order[:2]), (48 + t, 1))
    changing = initial.copy()
    for k in np.flatnonzero(r.random(t) < p):
        changing[48 + k :] = mask(r.permutation(5)[:2])
    return render(values, initial), render(values, changing)


def stack(streams):
    return tuple(map(np.stack, zip(*streams)))


def training_data(seed):
    r = rng(seed, 8)
    rates = r.uniform(0.01, 0.05, 256)
    data = np.stack([past(seed + 1 + i, 144, p)[1] for i, p in enumerate(rates)])
    queries = r.random((256, 144, 5)).argsort(-1)[:, :, :2]
    return data, queries, rates


def train(seed, x, y):
    state = {}
    learn(state, "", x, np.eye(2)[y.astype(int)], rng(seed, 9), True)
    return state
