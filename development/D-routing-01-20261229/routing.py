"""One learned gate deciding which triple gets the 61-graph budget."""
from pathlib import Path
import sys
import os

import numpy as np

DEV = Path(os.environ.get("IPVP_DEVELOPMENT", Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(DEV / "D-open-20-20261229"))
from agent20 import Ranker, Window, rng  # noqa: E402
from complement20 import context, pick, paired_feedback  # noqa: E402

DIM, WIDTH = 34, 64
LAMBDA = 20.0


def suggestions(w, ranker):
    """Three inexpensive menus, no graph fits or regime labels."""
    i, f = context(w)
    joint = ranker.scores(f)
    r = pick(i, f[:, 3])
    j = pick(i, joint)
    s = [i, j[1], next(k for k in r[1:] if k != j[1])]
    menus = np.array([r, j, s], dtype=np.int16)
    feat = np.column_stack((f[:, [1, 3, 5, 14]], joint))
    energy = w.y.T @ w.y
    summary = [
        f[i, 1],
        np.log(1e-10 + np.trace(energy)),
        np.linalg.det(energy) / (np.trace(energy)**2 + 1e-10),
        len(set(j).intersection(r)) / 3,
    ]
    vec = np.r_[summary, feat[menus[:, 1:]].ravel()]
    assert vec.shape == (DIM,)
    return menus, vec


class Switch:
    def __init__(self, seed):
        self.hidden = rng(seed, 702).normal(0, 1 / np.sqrt(DIM), (DIM, WIDTH))

    def embed(self, samples):
        z = np.clip((samples - self.center) / self.scale, -5, 5)
        return np.column_stack((np.ones(len(z)), z, np.tanh(z @ self.hidden)))

    def fit(self, samples, feedback, permutation):
        self.center = samples.mean(0)
        self.scale = np.maximum(1e-6, samples.std(0))
        v = self.embed(samples)
        # Second readout uses identical features with reassigned training feedback.
        y = np.log1p(feedback / 0.01)
        labels = np.column_stack((y, np.take_along_axis(y, permutation, axis=1)))
        penalty = np.eye(v.shape[1]) * LAMBDA
        penalty[0, 0] = 0
        self.weights = np.linalg.solve(v.T @ v + penalty, v.T @ labels)

    def predict(self, sample):
        return (self.embed(sample[None]) @ self.weights).reshape(2, 3)


def propose(w, ranker, gate):
    menus, vec = suggestions(w, ranker)
    scores = gate.predict(vec)
    return menus, scores


def deploy(words, x, y, ranker, gate):
    """One bounded action for one window. Discard all other proposals."""
    if x.shape != (48, 4) or y.shape != (48, 2):
        raise ValueError("Expected 48 pairs")
    w = Window(words, x, y)
    menus, scores = propose(w, ranker, gate)
    route = int(scores[0].argmin())
    g, _, _, cost = w.search(menus[route].tolist())
    return g, route, cost


def restore(raw, i):
    """Regenerate the two fixed random projections. Only inference is supported."""
    seed = int(raw['seeds'][i, 0])
    ranker, gate = Ranker(seed), Switch(seed + 100)
    ranker.w = raw['ranked'][i].copy()
    gate.center = raw['center'][i].copy()
    gate.scale = raw['scale'][i].copy()
    gate.weights = raw['weights'][i].copy()
    return ranker, gate
