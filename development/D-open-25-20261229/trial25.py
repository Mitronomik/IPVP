"""Private training and examination harness. The agent sees no targets or phase marks."""

import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import numpy as np
from agent25 import Agent, Prior, METHODS, CAP, rng, fit
from trial24 import Task, setup, damage

SEEDS = (2010101, 2020101, 2030101)
JOBS = [s + i for s in SEEDS for i in range(10)]
PATHS = ("C", "T", "D", "B", "F", "A")
STEPS = 320
HORIZON = 48


def stream(seed, i):
    r = rng(seed, 252, i)
    # A randomized chain with returns to earlier permutations.
    bank = [np.arange(6)]
    while len(bank) < 4:
        p = r.permutation(6)
        if all(np.all(p != a) for a in bank):
            bank.append(p)
    plan = [0] * int(r.integers(16, 30))
    current = 0
    while len(plan) < STEPS:
        other = int(r.choice([k for k in range(4) if k != current]))
        mode = r.integers(4)
        if mode == 0:
            plan.extend([other] * int(r.integers(2, 17)))
        elif mode == 1:
            d = bank[current].copy()
            ix = r.choice(6, 2, replace=False)
            d[ix] = d[ix[::-1]]
            bank.append(d)
            plan.extend([len(bank) - 1] * int(r.integers(25, 70)))
        else:
            current = other
        plan.extend([current] * int(r.integers(35, 81)))
    return (
        np.array(bank)[plan[:STEPS]],
        r.integers(240, size=STEPS),
        r.random((STEPS, 2)),
    )


def train(seed, out):
    source = seed + 700000
    words = setup(source)[0]
    tasks = [Task(source, t, words) for t in range(240)]
    log = np.empty((36, STEPS, 4), np.int8)
    features = []
    actions = []
    targets = []
    for i in range(36):
        a = Agent(seed, "explore")
        layouts, indices, coins = stream(seed, i)
        selected = []
        costs = []
        for t, k in enumerate(indices):
            task = tasks[k]
            result = a.choose(task.query, *coins[t])
            log[i, t] = result
            assert result[0] != result[1]
            if result[3] >= 0 and t + HORIZON <= STEPS:
                features.append(a.context[0])
                actions.append(result[3])
                selected.append(t)
            observed = [task.read(layouts[t, j])[0] for j in result[:2]]
            a.observe(observed, task.base)
            costs.append(min(1.0, observed[0] / max(0.01, task.base)))
        target = np.array(costs)
        targets.extend((target[t : t + HORIZON].mean(), target[t]) for t in selected)
    x, y, index = np.stack(features), np.array(targets), np.array(actions)
    models = []
    for i, label in enumerate((y[:, 0], y[:, 1], rng(seed, 253).permutation(y[:, 0]))):
        w, curve = fit(seed, x, index, label)
        models.append(w)
        out[f"curve{i}"] = curve
        for j, m in enumerate(w):
            out[f"weights{i}_{j}"] = m
    out["training"] = log
    out["train_words"] = np.array(words)
    out["train_obs"] = np.array([[task.query, task.base] for task in tasks])
    out["train_seen"] = np.array(
        [[task.cache.get(k, [np.nan])[0] for k in range(6)] for task in tasks]
    )
    out["samples"] = np.bincount(index, minlength=5)
    return models


def world(seed):
    words, c, layouts, h, _ = setup(seed)
    length = int(rng(seed, 254).integers(2, 17))
    w = np.zeros((len(PATHS), c[-1]), int)
    w[:-1, c[1] : c[2]] = 1
    w[:-1, c[3] :] = 2
    w[0, c[4] : c[5]] = 3
    w[1, c[4] : c[4] + length] = 3
    w[2, c[4] : c[5]] = 4
    return words, c, layouts, h, length, w


def advance(a, task, layout):
    decision = a.choose(task.query, *task.random)
    i, j, k, event = decision[:4]
    assert i != j and len(a.maps) <= CAP
    a.observe([task.read(layout[i])[0], task.read(layout[j])[0]], task.base)
    return i, j, k, event


def save(z, k, a):
    z[k + "maps"] = np.stack(a.maps)
    z[k + "born"] = np.array(a.born, dtype=np.int16)
    if a.method == "learned":
        z[k + "w"] = a.gate.w.copy()
        z[k + "p"] = a.gate.p.copy()


def life(seed):
    z = {}
    models = train(seed, z)
    words, c, layouts, h, L, w = world(seed)
    n = c[-1]
    obs = np.empty((n, 6))
    ledger = np.full((n, 6, 2), np.nan)
    rows = np.empty((len(PATHS), n, len(METHODS), 4), np.int8)
    groups = [
        [
            Prior(seed)
            if name == "v15"
            else Agent(seed, name, models[k] if k < 3 else None)
            for k, name in enumerate(METHODS)
        ]
        for _ in PATHS
    ]
    tests = {}
    for t in range(n):
        pos = t
        while c[3] <= t < c[4] and rng(seed, 611, pos).integers(6) == h:
            pos += n
        task = Task(seed, pos, words)
        obs[t] = [pos, task.key, task.query, task.base, *task.random]
        if t == c[4]:
            for k, a in enumerate(groups[4]):
                save(z, f"pre{k}", a)
                # Same fault rule as Open 24, applied to each agent's own active map.
                (x, _), row = damage(a, layouts[2], h)
                z[f"fault{k}"] = row
                groups[4][k] = x
            for key, r in (("delayC", 0), ("delayT", 1), ("blockF", 4)):
                clone = deepcopy(groups[r][0])
                clone.can_grow = False
                tests[key] = (clone, r, t, c[5])
                z[key] = np.empty((c[5] - c[4], 4), np.int8)
        if t == c[5]:
            for k, a in enumerate(groups[0]):
                save(z, f"C{k}", a)
                save(z, f"F{k}", groups[4][k])
            clone = deepcopy(groups[0][0])
            clone.can_grow = False
            tests["blockR"] = (clone, 0, t, t + 24)
            z["blockR"] = np.empty((24, 4), np.int8)
        for key, (a, r, start, end) in tests.items():
            if start <= t < end:
                if key.startswith("delay") and t - start == 16:
                    a.can_grow = True
                z[key][t - start] = advance(a, task, layouts[w[r, t]])
                if t + 1 == end:
                    save(z, key, a)
        for r, group in enumerate(groups):
            layout = layouts[w[r, t]]
            for k, a in enumerate(group):
                rows[r, t, k] = advance(a, task, layout)
        for k, v in task.cache.items():
            ledger[t, k] = v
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
