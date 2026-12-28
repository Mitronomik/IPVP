"""Simulator and offline tape construction. No law or boundary enters the network."""

import sys
from pathlib import Path
import numpy as np

DEV = Path(__file__).resolve().parents[1]
sys.path.append(str(DEV / "D-open-06-20261228"))
from panels import rng as rng, stack as stack  # noqa: E402

SEEDS = (207001, 217001, 227001)
N = 96
T = 3 * 128 + 96
BRANCHES = ("A", "B", "D", "C", "stable")
POLICIES = ("bank", "one", "erase", "window", "random")


def patterns(r, transfer=False):
    if transfer:
        return r.choice([-1, 1], (4, 16)).astype(np.int8)
    h = np.ones((1, 1), np.int8)
    for _ in range(4):
        h = np.block([[h, h], [h, -h]])
    return (
        h[r.permutation(16)[:4]][:, r.permutation(16)] * r.choice([-1, 1], 16)
    ).astype(np.int8)


def lesson(seed, gen, i):
    r = rng(seed, 7, gen, i)
    laws = patterns(r)
    route = []
    a = int(r.integers(4))
    while len(route) < 352:
        route += [a] * int(r.integers(48, 97))
        a = (a + int(r.integers(1, 4))) % 4
    x = r.integers(16, size=352, dtype=np.int8)
    y = laws[route[:352], x] * np.where(r.random(352) < 0.06, -1, 1)
    return x, y.astype(np.int8)


def exam(seed, transfer=False):
    r = rng(seed, 8, int(transfer))
    laws = patterns(r, transfer)
    ends = np.cumsum(r.integers(96, 129, size=3))
    x = r.integers(16, size=T, dtype=np.int8)
    noise = np.where(r.random(T) < (0.12 if transfer else 0.06), -1, 1).astype(np.int8)
    route = np.searchsorted(ends, np.arange(T), side="right")
    paths = np.tile(route, (4 if transfer else 5, 1))
    paths[:4, ends[-1] :] = np.array([0, 1, 3, 2])[:, None]
    if not transfer:
        paths[-1] = 0
    truth = laws[paths, x]
    return x, truth, noise, ends, laws


def tape(x, y):
    # Histories with an exclusive upper endpoint; the current response is withheld.
    n, t = x.shape
    counts = np.zeros((n, t + 1, 16), np.int16)
    np.put_along_axis(counts[:, 1:], x[:, :, None], y[:, :, None], axis=-1)
    np.cumsum(counts, axis=1, out=counts)
    histories = []
    for k in (6, 16, 12, 32):
        h = counts[:, :-1].copy()
        h[:, k:] -= counts[:, : -1 - k]
        histories.append(h.astype(np.int8).transpose(1, 0, 2).copy())
    return x.T.copy(), y.T.copy(), *histories
