"""Private simulator and paired interventions, Open 24."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import numpy as np
from agent24 import METHODS, make, CAP, known, rng
from trial22 import Task

SEEDS = (1910101, 1920101, 1930101)
JOBS = [s + i for s in SEEDS for i in range(10)]
PATHS = ("C", "B", "D", "T", "A")


def setup(seed):
    r = rng(seed, 241)
    words = []
    for length in (2, 2, 3, 3, 4, 4):
        while True:
            w = "".join(r.choice(list("SCQM"), length))
            if w not in words:
                words.append(w)
                break
    c = np.r_[
        0,
        np.cumsum(
            [
                r.integers(a, b + 1)
                for a, b in (
                    (45, 60),
                    (110, 135),
                    (45, 60),
                    (150, 175),
                    (140, 165),
                    (100, 120),
                )
            ]
        ),
    ]
    layouts = [np.arange(6)]
    while len(layouts) < 4:
        p = r.permutation(6)
        if all(np.all(p != a) for a in layouts):
            layouts.append(p)
    missing = int(r.integers(6))
    d = layouts[2].copy()
    ix = r.choice(np.flatnonzero(d != missing), 2, replace=False)
    d[ix] = d[ix[::-1]]
    layouts.append(d)
    worlds = np.zeros((5, c[-1]), dtype=int)
    worlds[:4, c[1] : c[2]] = 1
    worlds[:4, c[3] :] = 2
    worlds[0, c[4] : c[5]] = 3
    worlds[2, c[4] : c[5]] = 4
    worlds[3, c[4] : c[4] + 6] = 3
    return words, c, np.array(layouts), missing, worlds


def step(task, layout, a):
    if a.method == "full" and len(a.maps) >= CAP:
        a.allow = False
    result = a.choose(task.query, *task.random)
    x, y = result[:2]
    assert x != y and len(a.maps) <= CAP
    a.observe([task.read(layout[x])[0], task.read(layout[y])[0]], task.base)
    return result


def state(out, name, a):
    out[name + "maps"] = np.stack(a.maps)
    out[name + "born"] = np.array(a.born)
    out[name + "id"] = a.active
    g = a.judge if a.method == "full" else a.gate
    for key in ("w", "p", "hidden"):
        out[name + key] = getattr(g, key).copy()
    if a.method != "full":
        out[name + "count"] = np.stack(a.count)


def damage(a, layout, h):
    j = a.active
    m = a.maps[j]
    good = np.flatnonzero(
        known(m) & (layout[m.argmax(1)] == np.arange(6)) & (np.arange(6) != h)
    )
    x = a.fork(lock=False)
    row = -1
    if j and len(good) >= 2:
        row = good[0]
        x.maps[j][row] = m[good[1]]
    y = x.fork(lock=False)
    y.repair = False
    return (x, y), row


def life(seed):
    words, c, layouts, h, worlds = setup(seed)
    n = c[-1]
    obs = np.empty((n, 6))
    ledger = np.full((n, 6, 2), np.nan)
    rows = np.empty((5, n, len(METHODS), 5))
    fault = np.empty((c[5] - c[4], 2, 5))
    frozen = np.empty((24, 2, 5))
    groups = [[make(seed, m) for m in METHODS] for path in PATHS]
    out = {}
    for t in range(n):
        pos = t
        while c[3] <= t < c[4] and rng(seed, 611, pos).integers(6) == h:
            pos += n
        task = Task(seed, pos, words)
        assert not (c[3] <= t < c[4] and task.key == h)
        obs[t] = [pos, task.key, task.query, task.base, *task.random]
        if t == c[4]:
            a = groups[0][0]
            state(out, "prior", a)
            j = a.active
            damaged, out["damage"] = damage(a, layouts[2], h)
        if c[4] <= t < c[5]:
            for k, x in enumerate(damaged):
                fault[t - c[4], k] = step(task, layouts[2], x)
        if t == c[5]:
            a = groups[0][0]
            for i, g in enumerate(groups):
                state(out, f"x{i}", g[0])
            for i, x in enumerate(damaged):
                state(out, f"damaged{i}", x)
            tests = [a.fork(), a.fork(exclude=[j] if j else [])]
        if c[5] <= t < c[5] + 24:
            for k, x in enumerate(tests):
                frozen[t - c[5], k] = step(task, layouts[2], x)
                if t == c[5] + 23:
                    for key, v in (("maps", x.maps), ("w", x.gate.w), ("p", x.gate.p)):
                        np.testing.assert_array_equal(v, out["x0" + key])
        for r, group in enumerate(groups):
            for k, a in enumerate(group):
                rows[r, t, k] = step(task, layouts[worlds[r, t]], a)
        for key, v in task.cache.items():
            ledger[t, key] = v
    for r, group in enumerate(groups):
        for k, a in enumerate(group):
            state(out, f"end{r}_{k}", a)
    out.update(
        words=np.array(words),
        cuts=c,
        layouts=layouts,
        h=h,
        worlds=worlds,
        obs=obs,
        ledger=ledger,
    )
    for key, v in (("rows", rows), ("fault", fault), ("frozen", frozen)):
        out[key] = v[..., :4].astype(np.int8)
        out[key + "score"] = v[..., 4].astype(np.float32)
    return out


def run(seed, folder, verify):
    z = life(seed)
    path = folder / f"life{seed}.npz"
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
        jobs = [pool.submit(run, seed, args.folder, args.verify) for seed in JOBS]
        for j in jobs:
            j.result()
