"""Private simulator and preregistered intervention on memory after one purchase."""

import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import numpy as np
from agent34 import (
    PREV,
    Review,
    Explorer,
    Sample,
    values,
    pick,
    PATHS,
    METHODS,
    JOBS,
    N,
    backbone,
    world,
    save,
    source,
    timeline,
    rng,
    describe,
    load,
    train,
)
from trials33 import args_for as parent_args, record, environment


def args_for(seed, z):
    return parent_args(seed - 100000, z), load(z, "verify"), load(z, "search")


def panels(z):
    n = len(PATHS)
    states = np.empty((n, N, 2), np.int8)
    tapes = np.empty((n, N, 5), np.int8)
    rates = np.empty((n, N))
    contexts = np.tile(z["ctx"], (n, 1))
    other = rng(int(z["seed"]), 343).random(N)
    contexts[-1] = np.where(other < 0.2, z["bad"], 1 - z["bad"])
    for i, name in enumerate(PATHS):
        for t in range(N):
            b, j = environment(
                "S" if name in ("X", "L", "H") else name,
                t,
                *z["cuts"],
                int(z["bad"]),
                int(z["role"]),
            )
            if name == "X" and t >= z["cuts"][2]:
                j = 1 - j
            states[i, t] = b, j
            p = 0.48 if b == contexts[i, t] else 0.02
            q = 0.33 if name == "L" else 0.25
            rates[i, t] = p
            y = int(z["target"][t])
            m = y ^ int(z["shared"][t] < p)
            echo = m ^ int(name == "O" and z["flip"][t] < 0.15)
            replies = [echo, echo]
            a, b1, f = z["cal"][t]
            counts = [int(((a < p) ^ ((name == "O") & (f < 0.15))).sum())] * 2
            if j >= 0:
                replies[j] = y ^ int(z["fresh"][t] < q)
                counts[j] = int((b1 < q).sum())
            tapes[i, t] = m, *replies, *counts
    z.update(states=states, tapes=tapes, rates=rates, contexts=contexts)


def focused(events, z, r):
    c, d, _ = z["cuts"]
    old = int(z["role"])
    past = events[r, c:d]
    paid = np.maximum(past[..., 0], past[..., 6])
    out = []
    for col in paid.T:
        recent = col[col >= 0][-8:]
        out.append((recent == old).sum() >= 6 and (recent != old).sum() <= 1)
    return np.array(out)


def pairs(w):
    rows = []
    for mode in ("search", "blind", "myopic", "swap"):
        result = []
        for a, b in [(2, 12), (12, 2), (12, 12)]:
            s = Sample()
            s.rows = [[0, 3] * (a // 2), [0, 3] * (b // 2)]
            s.age = [4, 4]
            score, now, info, _ = values(w, s, np.array([0.48, 0.48]), mode, 0.25, 0.01)
            result.append([pick(score, tie) for tie in (0, 1)] + [*score, *now, *info])
        rows.append(result)
    return np.array(rows)


def life(seed):
    w, curve, n = train(seed)
    z = dict(seed=seed, curve=curve, examples=n, pairs=pairs(w))
    for k, v in enumerate(w):
        z["search" + str(k)] = v
    with np.load(PREV / "raw" / f"life{seed-100000}.npz", allow_pickle=False) as f:
        for key in ["actor", "q"] + [
            name + str(i) for name in ("net", "w", "verify") for i in range(4)
        ]:
            z[key] = f[key]
    a, old, _ = backbone(seed - 400000)
    a.seed = seed
    words, _, layouts, *_ = world(seed)
    plan, _ = timeline(seed, 6)
    r = rng(seed, 344)
    cuts = r.integers([64, 160, 216], [89, 185, 233])
    bad, role = r.integers(2, size=2)
    z.update(
        words=np.array(words), layouts=layouts, plan=plan, cuts=cuts, bad=bad, role=role
    )
    data = []
    for t in range(N):
        move, record0, pack = source(seed, words, t, a, layouts[plan[t]], old)
        data.append((move, record0, *record(seed, t, pack[0])))
    for k, v in zip(
        "moves records ctx target tie shared fresh flip rows gap cache cal".split(),
        zip(*data),
        strict=True,
    ):
        z[k] = np.asarray(v)
    save(z, "end", a)
    panels(z)
    args, net, _ = args_for(seed, z)
    events = np.empty((len(PATHS), N, len(METHODS), 8), np.int16)
    traces = np.empty((len(PATHS), N, 14))
    snapshots = []
    descriptions = list(map(describe, z["rows"]))
    _, d, _ = cuts
    fork = None
    start = -1
    twin = np.full((48, 8), -1, np.int16)
    shadow = np.full((2, 89), -1.0)
    for i, name in enumerate(PATHS):
        group = [Explorer(m, Review("review", *args), net, w) for m in METHODS]
        snaps = []
        for t in range(N + 1):
            if t in (0, *cuts, N):
                snaps.append([b.state() for b in group])
            if t == N:
                break
            if t == d and i == 2:
                ready = focused(events, z, i)[0]
            m, u, v, c0, c1 = map(int, z["tapes"][i, t])
            _, x, h = descriptions[t]

            def act(b):
                return b.choose(
                    (m, x, h),
                    int(z["contexts"][i, t]),
                    z["gap"][t],
                    lambda j: (u, v)[j],
                    lambda j: (c0, c1)[j],
                    int(z["tie"][t]),
                    (
                        z["rates"][i, t],
                        int(z["states"][i, t, 1]),
                        0.33 if name == "L" else 0.25,
                    )
                    if b.mode == "oracle"
                    else None,
                )

            for k, agent in enumerate(group):
                event, log = act(agent)
                events[i, t, k] = event
                if k == 0:
                    traces[i, t] = (*log, *agent.detail)
                    if (
                        i == 2
                        and d <= t < d + 48
                        and ready
                        and start < 0
                        and event[6] == 1 - role
                    ):
                        start = t
                        fork = deepcopy(agent)
                        fork.observe(z["cache"][t, :2], hide=True)
                        shadow[0] = fork.state()
                agent.observe(z["cache"][t, :2])
            if i == 2 and 0 <= start < t <= start + 48:
                twin[t - start - 1] = act(fork)[0]
                fork.observe(z["cache"][t, :2])
                if t == start + 48:
                    shadow[1] = fork.state()
        snapshots.append(snaps)
    z.update(
        events=events,
        traces=traces,
        snapshots=np.array(snapshots),
        start=start,
        twin=twin,
        shadow=shadow,
    )
    return z


def run(seed, folder, verify):
    z = life(seed)
    path = folder / f"life{seed}.npz"
    if verify:
        with np.load(path, allow_pickle=False) as archive:
            assert set(z) == set(archive.files)
            for k, v in z.items():
                np.testing.assert_array_equal(v, archive[k], strict=True)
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
