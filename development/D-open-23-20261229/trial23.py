"""Private evaluation harness. The agent never receives phase or target identifiers."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import numpy as np
from agent23 import METHODS, make
from trial22 import Task, schedule, library, rng, SEEDS as PREV

PATHS = ("ABAB", "ABCB", "ABBB", "AAAA", "ABDB")
SEEDS = (1810101, 1820101, 1830101)
LIMIT = 24
JOBS = [(s + i, PREV[j], i) for j, s in enumerate(SEEDS) for i in range(10)]


def memory_ids(a, c):
    return [
        j
        for j, (b, d) in enumerate(zip(a.born, a.sealed))
        if c[1] <= b < c[2] and b < d <= c[2]
    ]


def archive(out, name, a):
    out["maps" + name] = np.stack(a.maps)
    out["born" + name] = np.array(a.born)
    out["sealed" + name] = np.array(getattr(a, "sealed", a.born))
    out["w" + name] = a.judge.w.copy()
    out["p" + name] = a.judge.p.copy()
    out["pool" + name] = np.array(getattr(a, "pool", range(len(a.maps))))


def play(task, layout, a):
    decision = a.choose(task.query, *task.random)
    addresses = list(decision[:2])
    if len(set(addresses)) != 2:
        raise AssertionError("budget")
    errors = [task.read(layout[k])[0] for k in addresses]
    a.observe(errors, task.base)
    return decision


def life(seed, old, i):
    words = library(old, i)
    c, layouts = schedule(seed)
    d = layouts[1].copy()
    ix = rng(seed, 231).choice(6, 2, replace=False)
    d[ix] = d[ix[::-1]]
    layouts = np.vstack([layouts, d])
    n = c[-1]
    obs = np.empty((n, 5))
    # A loss dictionary indexed by program, stored once for replay of all arms.
    ledger = np.full((n, 6, 2), np.nan)
    rows = np.empty((len(PATHS), n, len(METHODS), 5))
    frozen = np.empty((LIMIT, 3, 5))
    blocked = np.empty((c[3] - c[2], 5))
    groups = [[make(seed, m) for m in METHODS] for path in PATHS]
    out = {}
    for t in range(n):
        phase = int(np.searchsorted(c, t, side="right") - 1)
        task = Task(seed, t, words)
        obs[t] = [task.key, task.query, task.base, *task.random]
        if t == c[2]:
            block = groups[1][0].fork(freeze=False)
        if c[2] <= t < c[3]:
            blocked[t - c[2]] = play(task, layouts[2], block)
        if t == c[3]:
            a = groups[0][0]
            tests = [a.fork(), a.fork(random=True), a.fork(exclude=memory_ids(a, c))]
            archive(out, "pre", a)
        if c[3] <= t < c[3] + LIMIT:
            for k, clone in enumerate(tests):
                frozen[t - c[3], k] = play(task, layouts[1], clone)
                if t == c[3] + LIMIT - 1:
                    for m, x in (
                        ("maps", clone.maps),
                        ("w", clone.judge.w),
                        ("p", clone.judge.p),
                    ):
                        np.testing.assert_array_equal(x, out[m + "pre"])
        for r, path in enumerate(PATHS):
            layout = layouts["ABCD".index(path[phase])]
            for j, a in enumerate(groups[r]):
                rows[r, t, j] = play(task, layout, a)
        for k, v in task.cache.items():
            ledger[t, k] = v
    for r, group in enumerate(groups):
        for j, a in enumerate(group):
            archive(out, f"{r}_{j}", a)
    archive(out, "ban", block)
    out.update(
        hidden=groups[0][0].judge.hidden,
        cuts=c,
        layouts=layouts,
        obs=obs,
        ledger=ledger,
    )
    for name, x in (("rows", rows), ("frozen", frozen), ("blocked", blocked)):
        out[name] = x[..., :4].astype(np.int16)
        out[name + "_score"] = x[..., 4].astype(np.float32)
    return out


def run(job, folder, verify):
    z = life(*job)
    path = folder / f"life{job[0]}.npz"
    if verify:
        with np.load(path, allow_pickle=False) as f:
            assert set(f.files) == set(z)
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
        jobs = [pool.submit(run, job, args.folder, args.verify) for job in JOBS]
        for j in jobs:
            j.result()
