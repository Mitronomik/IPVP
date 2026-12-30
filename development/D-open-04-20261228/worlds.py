"""IPVP-D Open 04. Matched worlds and experimental interventions."""

from pathlib import Path
import sys
import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1] / "D-open-03-20261228"))
from experiment import RNN, fit, mse, predict, rng, orthogonal

CAUSES = ("M", "D", "S", "A", "AD", "AS")
FIXES = ("archive", "mix", "new", "wide_mix", "wide_new")
PROBES = ("archive", "current", "revisit", "repeat")
STEPS = {1: 144, 2: 63, 3: 37}


def generate(seed, shift):
    r = rng(seed, 17)
    q = orthogonal(r, 4)
    u, v = orthogonal(r, 2)
    beta = r.choice([-1.0, 1.0]) * r.uniform(0.65, 1.25)
    gamma = r.uniform(0.65, 1.15)
    scale, sigma = (1.45, 0.07) if shift else (1.0, 0.02)
    if shift:
        v = r.choice([-1.0, 1.0]) * u
    small = RNN.new(1, rng(seed, 18))
    small.A[0] = q[0]
    small.B.fill(0.0)
    small.C[:, 0] = u
    medium = small.grow(1, rng(seed, 19))
    big = medium.grow(1, rng(seed, 20))

    def draw(n, kind):
        z = r.uniform(-scale, scale, (n, 4))
        noise = r.normal(0, sigma, (2, n, 2))
        past = kind in ("old", "archive", "revisit")
        xs = []
        ys = []
        tests = []
        for cause in CAUSES:
            inp = z.copy()
            if past and "D" in cause:
                inp[:, 1] = 0
            a, b, c, _ = inp.T
            original = u * np.tanh(a[:, None])
            added = gamma * v * np.tanh(c[:, None]) if "A" in cause else 0.0
            current = u * np.tanh((a + beta * b)[:, None]) + added
            true = original + added if past and "S" in cause else current
            first = true if kind == "exam" else true + noise[0]
            second = current + noise[1] if kind in ("revisit", "repeat") else original
            xs.append(inp @ q)
            ys.append(first)
            errors = ((first - second) ** 2).mean(1)
            tests.append([errors.mean(), errors.std()])
        return np.stack(xs), np.stack(ys), np.stack(tests)

    observations = [
        draw(n, k)[:2]
        for n, k in [(24, "old"), (24, "now"), (96, "future"), (256, "exam")]
    ]
    probes = np.stack([draw(12, k)[2] for k in PROBES], axis=1)
    alert = np.full((6, 1), np.tanh(beta) ** 2 / 2)
    return observations, probes, alert, (small, medium, big)


def prior_history(seed, k):
    # Independent calibration. No part of the task generator enters this target.
    r = rng(seed, 31, k)
    a = orthogonal(r, 4)[:2]
    c = orthogonal(r, 2)
    x = r.uniform(-1, 1, (72, 4))
    y = np.tanh(x @ a.T) @ c + r.normal(0, 0.02, (72, 2))
    return x, y


def pack(models):
    return tuple(np.stack([m.arrays()[j] for m in models]) for j in range(5))


def flatten(w):
    return np.column_stack([p.reshape(len(p), -1) for p in w])


def restore(row, width):
    model = RNN.new(width, rng(13))
    offset = 0
    for p in model.arrays():
        p[:] = row[offset : offset + p.size].reshape(p.shape)
        offset += p.size
    assert offset == len(row)
    return model


def episodes(seeds, shift=False):
    scenes = [generate(int(seed), shift) for seed in seeds]
    log = dict(seeds=np.array(seeds), shift=np.array(shift))
    old, now, future, exam = [
        tuple(np.concatenate([w[0][i][j] for w in scenes]) for j in (0, 1))
        for i in range(4)
    ]
    for key, j in [("probes", 1), ("signal", 2)]:
        log[key] = np.repeat(np.concatenate([w[j] for w in scenes]), 2, axis=0)

    def mix(lft, rgt):
        return tuple(np.concatenate((a, b), axis=1) for a, b in zip(lft, rgt))

    batches = [
        mix(old, old),
        mix(old, now),
        mix(now, now),
        mix(old, now),
        mix(now, now),
    ]
    hist = []
    loss = []
    targets = []
    for width in [1, 2]:
        models = pack([w[3][width - 1] for w in scenes])
        log[f"initial{width}"] = flatten(models)
        prior = []
        for k in range(2):
            x, y = [
                np.stack(v)
                for v in zip(*(prior_history(int(seed), k) for seed in seeds))
            ]
            w, curve = fit(models, (x[:, :48], y[:, :48]), STEPS[width])
            log[f"past{width}_{k}"] = flatten(w)
            log[f"past_trace{width}_{k}"] = curve
            prior.append(mse(predict(w, x[:, 48:])[0], y[:, 48:]))
        hist.append(np.repeat(np.stack(prior, axis=1), 6, axis=0))
        blind = []
        truth = []
        for j, d in enumerate(batches):
            n = width + int(j >= 3)
            start = pack([w[3][n - 1] for w in scenes])
            weights = tuple(np.repeat(p, 6, axis=0) for p in start)
            w, curve = fit(weights, d, STEPS[n])
            log[f"weights{width}_{j}"] = flatten(w)
            log[f"trace{width}_{j}"] = curve
            blind.append(mse(predict(w, future[0])[0], future[1]))
            truth.append(mse(predict(w, exam[0])[0], exam[1]))
        loss.append(np.stack(blind, 1))
        targets.append(np.stack(truth, 1))
    # Order: seed, mechanism, width. Only signal, history and revealed probes go to the observer.
    for key, rows in [("history", hist), ("future", loss), ("exam", targets)]:
        log[key] = np.stack(rows, axis=1).reshape(-1, rows[0].shape[-1])
    return log
