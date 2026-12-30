"""Open 10A. A decision only receives observed pairs and candidate inputs."""

import argparse
from pathlib import Path
import numpy as np
from lab10 import (
    SEEDS,
    N,
    MODES,
    PRICE,
    BUDGET,
    batch,
    take,
    error,
    hidden,
    fit,
    assess,
    predict,
    rng,
    learn,
)

POLICIES = ("learned", "random", "far", "leverage", "shuffled", "frozen")


def priority(policy, f, s, order, frozen):
    if policy == "learned":
        return predict(s, f)
    if policy == "random":
        return order
    if policy == "far":
        return -f[:, :, 0]
    if policy == "leverage":
        return f[:, :, 3]
    if policy == "shuffled":
        return np.roll(predict(s, f), 1, axis=0)
    if policy == "frozen":
        return frozen
    raise ValueError(policy)


def path(z, s, policy, order):
    x, y = z["x"], z["y"]
    available = np.ones(z["menu"].shape[:2], bool)
    losses = []
    choices = []
    scores = []
    coefs = []
    for step in range(BUDGET + 1):
        f, w = assess(x, y, z["menu"])
        coefs.append(w)
        losses.append(error(hidden(z["test"]) @ w, z["target"]))
        if step == BUDGET:
            break
        if not step:
            frozen = predict(s, f)
        score = priority(policy, f, s, order, frozen)
        action = np.where(available, score, -np.inf).argmax(1)
        available[np.arange(len(x)), action] = False
        choices.append(action)
        scores.append(take(score, action))
        # Fixed-horizon shadow after voluntary stop is kept separate by prefix indexing.
        x = np.concatenate([x, take(z["menu"], action)[:, None]], axis=1)
        y = np.concatenate([y, take(z["reveal"], action)[:, None]], axis=1)
    return tuple(np.stack(a, 1) for a in (losses, choices, scores, coefs))


def all_first(z):
    losses = []
    for j in range(12):
        x = np.concatenate([z["x"], z["menu"][:, j : j + 1]], 1)
        y = np.concatenate([z["y"], z["reveal"][:, j : j + 1]], 1)
        losses.append(error(hidden(z["test"]) @ fit(x, y), z["target"]))
    return np.stack(losses, 1)


def changed_response(z, s, first):
    # Diagnostic only. Swap the first observation with its sign reversal, same commands.
    x = np.concatenate([z["x"], take(z["menu"], first)[:, None]], 1)
    y = np.concatenate([z["y"], -take(z["reveal"], first)[:, None]], 1)
    scores = predict(s, assess(x, y, z["menu"])[0])
    scores[np.arange(len(x)), first] = -np.inf
    return scores.argmax(1)


def exam(seed, s):
    seeds = np.arange(seed + 6000, seed + 6000 + N)
    order = rng(seed, 105).random((N, 12))
    out = dict(seeds=seeds)
    for mode in MODES:
        z = batch(seeds, mode)
        paths = [path(z, s, p, order) for p in POLICIES]
        losses, choices, scores, coefs = map(np.stack, zip(*paths))
        counts = (scores[0] > PRICE).cumprod(1).sum(1)
        full = all_first(z)
        np.testing.assert_allclose(
            take(full, choices[0, :, 0]), losses[0, :, 1], atol=1e-14
        )
        record = dict(
            loss=losses,
            actions=choices.astype(np.uint8),
            value=scores[0],
            count=counts.astype(np.uint8),
            weights=coefs[0],
            first=full,
            labels=z["labels"].astype(np.uint8),
            missing=z["missing"],
            changed=changed_response(z, s, choices[0, :, 0]).astype(np.uint8),
        )
        out.update({mode + "_" + k: v for k, v in record.items()})
    return out


def run(seed):
    net = learn(seed)
    return dict(**net, **exam(seed, net))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    out = parser.parse_args().out
    out.mkdir(exist_ok=False)
    for seed in SEEDS:
        target = out / f"{seed}.npz"
        np.savez_compressed(target, **run(seed))
        print(target, target.stat().st_size, flush=True)
