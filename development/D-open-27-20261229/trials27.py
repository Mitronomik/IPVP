"""Private training, challenge pairs, independent autonomous paths."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import numpy as np
from agent27 import (
    JOBS,
    METHODS,
    OPS,
    Task,
    Monitor,
    agents,
    world,
    damage,
    advance,
    save,
    rng,
    models,
    estimate,
    fit,
)


def request(seed, t, c, h, words):
    pos = int(t)
    while c[3] <= t < c[4] and rng(seed, 611, pos).integers(6) == h:
        pos += c[-1]
    return Task(seed, pos, words), pos


def initial(seed, base):
    words, c, layouts, h, _, _ = world(seed)
    a = Monitor(seed, base, "pass")
    a.method = "wait"
    trace = []
    for t in range(c[4]):
        task, _ = request(seed, t, c, h, words)
        phase = int(np.searchsorted(c, t, side="right") - 1)
        trace.append(advance(a, task, layouts[(0, 1, 0, 2)[phase]]))
    a.method = "long"
    return a, np.array(trace, np.int8)


def challenge(seed, i):
    # Same exogenous sequence for all four targeted operations.
    r = rng(seed, 272, i)
    layouts = []
    while len(layouts) < 120:
        layouts.extend([int(r.choice([0, 1, 2, 2, 3, 3, 4]))] * int(r.integers(10, 55)))
    return np.array(layouts[:120]), r.integers(240, size=120), r.random((120, 2))


def paid(a, task, layout, coins):
    move = a.choose(task.query, *coins)
    assert move[0] != move[1]
    pair = [task.read(layout[k]) for k in move[:2]]
    a.observe([v[0] for v in pair], task.base)
    return move, (min(0.5, pair[0][0]), pair[0][1])


def pairs(seed, base, size, out, key):
    words, _, layouts, _, _, _ = world(seed)
    a, trace = initial(seed, base)
    bank = [Task(seed, 5000 + t, words) for t in range(240)]
    pre = np.full((size, 4, 96, 4), -2, np.int8)
    steps = np.full((size, 4), -1, np.int16)
    logs = np.full((size, 4, 2, 24, 4), -2, np.int8)
    features = np.full((size, 4, 24), np.nan)
    results = np.full((size, 4, 2, 2), np.nan)
    for i in range(size):
        pattern, indices, coins = challenge(seed, i)
        for family, op in enumerate(OPS):
            b = a.fork(lock=False)
            used = 0
            for t in range(96):
                task = bank[indices[t]]
                ctx = b.info(task.query)
                if ctx is not None and op in ctx[1]:
                    if used < 2 or family not in b.recent[-3:]:
                        b.force = op
                        used += 1
                    else:
                        other = b.alternative(ctx, op, coins[t, 1])
                        if other is not None:
                            steps[i, family] = t
                            features[i, family] = b.features(ctx, op, other)
                            for option, act in enumerate((op, other)):
                                branch = b.fork(lock=False)
                                branch.force = act
                                cost = []
                                for k in range(t, t + 24):
                                    move, v = paid(
                                        branch,
                                        bank[indices[k]],
                                        layouts[pattern[k]],
                                        coins[k],
                                    )
                                    logs[i, family, option, k - t] = move
                                    cost.append(v)
                                results[i, family, option] = np.mean(cost, 0)
                            break
                pre[i, family, t] = paid(b, task, layouts[pattern[t]], coins[t])[0]
    out[key + "prefix"] = trace
    out[key + "words"] = np.array(words)
    out[key + "pre"] = pre
    out[key + "steps"] = steps
    out[key + "logs"] = logs
    out[key + "features"] = features
    out[key + "results"] = results
    out[key + "obs"] = np.array([[v.query, v.base] for v in bank])
    out[key + "bank"] = np.array(
        [[v.cache.get(k, (np.nan, np.nan)) for k in range(6)] for v in bank]
    )
    return steps >= 0, features, results


def train(seed, base, out):
    available, f, y = pairs(seed + 700000, base, 24, out, "train")
    x = f[available]
    target = (y[:, :, 0, 0] - y[:, :, 1, 0])[available]
    counts = x.copy()
    counts[:, 10:] = 0
    nets = []
    for i, (inp, label) in enumerate(
        ((x, target), (counts, target), (x, rng(seed, 273).permutation(target)))
    ):
        w, curve = fit(seed, inp, label)
        nets.append(w)
        out[f"curve{i}"] = curve
        for j, p in enumerate(w):
            out[f"net{i}_{j}"] = p
    return nets


def life(seed):
    z = {}
    base, old = models(seed)
    nets = train(seed, base, z)
    words, c, layouts, h, L, w = world(seed)
    n = c[-1]
    obs = np.empty((n, 6))
    ledger = np.full((n, 6, 2), np.nan)
    rows = np.empty((6, n, len(METHODS), 4), np.int8)
    groups = [agents(seed, base, old, nets) for _ in range(6)]
    reviews = []
    for t in range(n):
        task, pos = request(seed, t, c, h, words)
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
        for r, group in enumerate(groups):
            layout = layouts[w[r, t]]
            for k, a in enumerate(group):
                rows[r, t, k] = advance(a, task, layout)
                if k in (0, 1, 2, 5) and a.review is not None:
                    reviews.append((r, t, k, *a.review))
        for k, v in task.cache.items():
            ledger[t, k] = v
    for r, group in enumerate(groups):
        for k, a in enumerate(group):
            save(z, f"end{r}_{k}", a)
    z.update(
        rows=rows,
        reviews=np.array(reviews).reshape(-1, 6),
        cuts=c,
        layouts=layouts,
        h=h,
        L=L,
        worlds=w.astype(np.int8),
        obs=obs,
        ledger=ledger,
    )
    _, x, _ = pairs(seed, base, 12, z, "test")
    z["pred"] = np.stack(
        [estimate(net, x, k == 1) for k, net in enumerate(nets)], axis=2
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
