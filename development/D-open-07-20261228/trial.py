"""Train only on prediction loss, then evaluate once with fixed weights."""

from pathlib import Path
import argparse
import numpy as np
from streams import rng, lesson, exam, stack, tape, POLICIES, N, SEEDS
from bank import RNN, flatten, rollout


def train(seed):
    r = rng(seed, 17)
    mu = flatten(RNN.new(4, r))
    sd = np.full(len(mu), 0.45)
    center = [mu]
    hist = []
    for g in range(28):
        x, y = stack(lesson(seed, g, i) for i in range(16))
        weights = r.normal(mu, sd, (48, len(mu)))
        batch = tuple(np.tile(h, (1, 48) + (1,) * (h.ndim - 2)) for h in tape(x, y))
        fitness = rollout(weights, batch).reshape(48, 16)
        elite = weights[fitness.mean(1).argsort(kind="stable")[:8]]
        mu = 0.25 * mu + 0.75 * elite.mean(0)
        sd = np.maximum(0.045, 0.5 * sd + 0.5 * elite.std(0))
        center.append(mu)
        hist.append((x, y, weights, fitness))
    return dict(
        zip(("train_x", "train_y", "candidates", "brier"), stack(hist)),
        centers=np.stack(center),
    )


def evaluate(seeds, centers, transfer):
    x, truth, noise, ends, laws = stack(exam(int(s), transfer) for s in seeds)
    n, m, t = truth.shape
    cut = np.repeat(ends[:, -1], m)
    data = tape(np.repeat(x, m, 0), (truth * noise[:, None]).reshape(-1, t))
    results = []
    for mode in POLICIES:
        weights = centers[0 if mode == "random" else -1]
        traj = rollout(weights, data, mode, cut)
        results.append(tuple(a.reshape(n, m, *a.shape[1:]) for a in traj))
    actions, pred, snapshot, valid = stack(results)
    # All forks have the same prefix. Store it just once per policy and world.
    prefix = np.arange(t) < ends[:, -1, None]
    for arr in (actions, pred):
        assert np.all((arr[:, :, :4] == arr[:, :, :1]) | ~prefix[None, :, None, :])
    for arr in (snapshot, valid):
        assert np.all(arr[:, :, :4] == arr[:, :, :1])
    return dict(
        x=x,
        noise=noise,
        ends=ends,
        laws=laws,
        actions=actions,
        pred=pred,
        snapshot=snapshot[:, :, 0],
        valid=valid[:, :, 0],
    )


def run(seed):
    z = train(seed)
    z["seeds"] = np.arange(seed + 1000, seed + 1000 + N)
    for transfer, key in [(False, "main"), (True, "shift")]:
        result = evaluate(z["seeds"], z["centers"], transfer)
        z.update({key + "_" + k: v for k, v in result.items()})
    return z


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False)
    for seed in SEEDS:
        target = args.out / f"{seed}.npz"
        np.savez_compressed(target, **run(seed))
        print(target, target.stat().st_size, flush=True)
