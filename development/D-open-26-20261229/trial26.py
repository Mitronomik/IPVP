"""Private simulator. No clean target, boundary or intervention return enters training."""

import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from agent26 import (
    Player,
    METHODS,
    JOBS,
    PATHS,
    Task,
    advance,
    damage,
    world,
    train,
    save,
    rng,
    values,
)

CASES = ("C", "T", "D", "B", "F", "R")


def life(seed):
    z = {}
    models = train(seed, z)
    words, c, layouts, h, L, w = world(seed)
    n = c[-1]
    obs = np.empty((n, 6))
    ledger = np.full((n, 6, 2), np.nan)
    rows = np.empty((6, n, len(METHODS), 4), np.int8)
    groups = [
        [Player(seed, "long", m) for m in models] + [Player(seed, "wait")]
        for _ in PATHS
    ]
    times = np.full(6, -1, np.int16)
    alt = np.full((6, 5, 48, 4), -2, np.int8)
    estimates = np.full((6, 5, 5), np.nan)
    choice = np.full((6, len(METHODS)), -1, np.int8)
    forks = {}
    for t in range(n):
        pos = t
        while c[3] <= t < c[4] and rng(seed, 611, pos).integers(6) == h:
            pos += n
        task = Task(seed, pos, words)
        obs[t] = [pos, task.key, task.query, task.base, *task.random]
        if t == c[4]:
            for k, a in enumerate(groups[4]):
                save(z, f"pre{k}", a)
                (x, _), row = damage(a, layouts[2], h)
                z[f"fault{k}"] = row
                groups[4][k] = x
        if t == c[5]:
            for k, a in enumerate(groups[0]):
                save(z, f"C{k}", a)
                save(z, f"F{k}", groups[4][k])
        for case in range(6):
            r = case if case < 5 else 0
            start, end = c[4:6] if case < 5 else c[5:7]
            if start <= t <= end - 48 and times[case] < 0:
                a = groups[r][-1]
                ctx = a.info(task.query)
                if ctx is not None:
                    times[case] = t
                    for k, m in enumerate(models):
                        scores = values(m, ctx[0])
                        estimates[case, k] = scores
                        choice[case, k] = min(ctx[1], key=lambda j: scores[j])
                    choice[case, -1] = a.decide(ctx, task.random[1])
                    forks[case] = {}
                    for op in ctx[1]:
                        b = a.fork(lock=False)
                        b.method = "long"
                        b.weights = models[0]
                        b.force = int(op)
                        forks[case][op] = b
            if case in forks:
                off = t - times[case]
                for op, b in forks[case].items():
                    alt[case, op, off] = advance(b, task, layouts[w[r, t]])
                    if off == 0:
                        assert alt[case, op, off, 3] == op
                if off == 47:
                    del forks[case]
        for r, group in enumerate(groups):
            layout = layouts[w[r, t]]
            for k, a in enumerate(group):
                rows[r, t, k] = advance(a, task, layout)
        for k, v in task.cache.items():
            ledger[t, k] = v
    assert not forks
    for r, group in enumerate(groups):
        for k, a in enumerate(group):
            save(z, f"end{r}_{k}", a)
    z.update(
        words=np.array(words),
        rows=rows,
        cuts=c,
        layouts=layouts,
        h=h,
        L=L,
        worlds=w.astype(np.int8),
        obs=obs,
        ledger=ledger,
        times=times,
        alt=alt,
        estimates=estimates,
        choice=choice,
    )
    return z


def run(seed, folder, verify):
    z = life(seed)
    path = folder / f"life{seed}.npz"
    if verify:
        with np.load(path, allow_pickle=False) as f:
            assert set(z) == set(f.files)
            for k, v in z.items():
                np.testing.assert_array_equal(v, f[k], strict=True)
    else:
        with path.open("xb") as f:
            np.savez_compressed(f, **z)
    print(path, len(z), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if not args.verify:
        args.folder.mkdir(exist_ok=False)
    with ProcessPoolExecutor(4) as pool:
        jobs = [pool.submit(run, seed, args.folder, args.verify) for seed in JOBS]
        for j in jobs:
            j.result()
