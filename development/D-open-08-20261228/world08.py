"""Coupled worlds. Laws, labels and probe positions belong only to the evaluator."""

from pathlib import Path
import sys
import numpy as np

BASE = Path(__file__).resolve().parents[1] / "D-open-07-20261228"
sys.path.append(str(BASE))
from streams import rng as rng, patterns, stack as stack  # noqa: E402
from bank import Bank as Bank, VALUE as VALUE  # noqa: E402
from metrics import assignment as assignment  # noqa: E402
from experiment import Adam as Adam  # noqa: E402

FITS = (308001, 318001, 328001)
N = 128
S = 336
T = S + 192
BRANCH = ("partial", "exact", "novel", "same", "material", "shape", "blind")
TIMES = (0, 8, 16, 24, 32, 48, 64, 96, 128, 144, 160, 192)


def pretrained(seed):
    number = (207001, 217001, 227001)[FITS.index(seed)]
    with np.load(BASE / "raw" / f"{number}.npz") as f:
        return f["centers"][-1]


def world(seed):
    r = rng(seed, 80)
    laws = patterns(r)
    a, b, c, d = laws
    diff = r.permutation(np.flatnonzero(a != b)).reshape(4, 2)
    same = r.permutation(np.flatnonzero(a == b)).reshape(4, 2)
    feat = np.empty((16, 2), np.int8)
    for indices in (diff, same):
        feat[indices] = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])[:, None]
    held = diff[:, 0]
    available = np.setdiff1d(np.arange(16), held)
    flip = r.permutation(16)[:3]
    partial = a.copy()
    partial[flip] *= -1
    route = feat == r.integers(2, size=2)
    mix = np.where(route, a[:, None], b[:, None])
    independent = r.integers(2, size=16).astype(bool)
    independent[held] = r.permutation(4) < 2
    blind = np.where(independent, a, b)
    rules = np.stack([partial, a, d, c, *mix.T, blind])
    ends = np.cumsum(r.integers(104, 121, size=2))
    prefix = r.integers(16, size=S, dtype=np.int8)
    post = np.concatenate([r.permutation(16) for _ in range(12)])
    support = r.permutation(
        np.r_[available, available, r.choice(available, 8, replace=False)]
    )
    x = np.tile(np.r_[prefix, post], (len(rules), 1)).astype(np.int8)
    x[4:, S : S + 32] = support
    truth = rules[np.arange(len(rules))[:, None], x]
    truth[:, :S] = laws[np.searchsorted(ends, np.arange(S), side="right"), prefix]
    truth[0, S + 128 :] = a[x[0, S + 128 :]]
    u = r.random(T)
    return dict(
        laws=laws,
        rules=rules,
        feat=feat,
        held=held.astype(np.int8),
        flip=flip.astype(np.int8),
        ends=ends,
        x=x,
        truth=truth,
        noise=np.where(u < 0.06, 2, np.where(u < 0.12, 1, 0)).astype(np.int8),
    )


def panel(seeds):
    worlds = [world(int(seed)) for seed in seeds]
    return {k: np.stack([w[k] for w in worlds]) for k in worlds[0]}


def observations(z, shift):
    return z["truth"] * np.where(z["noise"][:, None] > int(not shift), -1, 1).astype(
        np.int8
    )


def lesson(seed):
    z = panel(range(seed + 1, seed + 385))
    r = rng(seed, 81)
    route = r.integers(6, size=384)
    i = np.arange(384)
    return dict(
        train_branch=route,
        train_x=z["x"][i, route],
        train_y=observations(z, False)[i, route],
        train_feat=z["feat"],
    )
