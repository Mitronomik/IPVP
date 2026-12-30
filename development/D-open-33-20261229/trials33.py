"""Private matched interventions for Open 33."""

import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from agent33 import (
    PREV,
    SCHOOL,
    Review,
    Verifier,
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
    bellman,
    train,
)
from trials30 import messages


def args_for(seed, z):
    with np.load(SCHOOL / "raw" / f"life{seed-300000}.npz", allow_pickle=False) as f:
        V = bellman(f["gains0"], f["tprice"])
    return load(z, "net"), z["q"], load(z, "w"), V, z["actor"]


def environment(name, t, c, d, e, bad, role):
    if name in ("S", "O") and t >= d:
        role = 1 - role
    if name == "N":
        role = -1
    if name == "T" and t >= d:
        bad = 1 - bad
    if name == "A" or t < c or (name == "R" and t >= e):
        bad = -1
    return bad, role


def record(seed, t, pred):
    r = rng(seed, 333, t)
    k, y, tie = r.integers(2, size=3)
    shared, fresh, flip = r.random(3)
    votes = messages(r, 0, (5, 5))
    noise = r.normal(0, 0.06, (16, 2))
    gap = np.mean((pred[0, :48] - pred[1, :48]) ** 2)
    feedback = np.mean((pred[:, 48:64] - pred[y, 48:64] - noise) ** 2, axis=(1, 2))
    clean = np.mean((pred[:, 64:192] - pred[y, 64:192]) ** 2, axis=(1, 2))
    return (
        k,
        y,
        tie,
        shared,
        fresh,
        flip,
        votes,
        gap,
        np.r_[feedback, clean],
        r.random((3, 4)),
    )


def panels(z):
    n = len(PATHS)
    states = np.empty((n, N, 2), np.int8)
    tapes = np.empty((n, N, 5), np.int8)
    rates = np.empty((n, N))
    for i, name in enumerate(PATHS):
        for t in range(N):
            b, j = environment(name, t, *z["cuts"], int(z["bad"]), int(z["role"]))
            states[i, t] = b, j
            p = (0.34 if name == "W" else 0.48) if b == z["ctx"][t] else 0.02
            rates[i, t] = p
            y = int(z["target"][t])
            m = y ^ int(z["shared"][t] < p)
            echo = m ^ int(name == "O" and z["flip"][t] < 0.15)
            replies = [echo, echo]
            a, b1, f = z["cal"][t]
            counts = [int(((a < p) ^ ((name == "O") & (f < 0.15))).sum())] * 2
            if j >= 0:
                replies[j] = y ^ int(z["fresh"][t] < 0.25)
                counts[j] = int((b1 < 0.25).sum())
            tapes[i, t] = m, *replies, *counts
    z.update(states=states, tapes=tapes, rates=rates)


def life(seed):
    net, curve, n = train(seed)
    z = dict(curve=curve, examples=n)
    for i, p in enumerate(net):
        z["verify" + str(i)] = p
    with np.load(PREV / "raw" / f"life{seed-100000}.npz", allow_pickle=False) as f:
        for key in ["actor", "q"] + [
            name + str(i) for name in ("net", "w") for i in range(4)
        ]:
            z[key] = f[key]
    a, old, _ = backbone(seed - 300000)
    a.seed = seed
    words, _, layouts, *_ = world(seed)
    plan, _ = timeline(seed, 6)
    r = rng(seed, 334)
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
    args = args_for(seed, z)
    events = np.empty((len(PATHS), N, len(METHODS), 8), np.int16)
    traces = np.empty((len(PATHS), N, 8))
    snapshots = []
    descriptions = list(map(describe, z["rows"]))
    for i, name in enumerate(PATHS):
        group = [Verifier(m, Review("review", *args), net) for m in METHODS]
        snaps = []
        for t in range(N + 1):
            if t in (0, *cuts, N):
                snaps.append([b.state() for b in group])
            if t == N:
                break
            m, u, v, c0, c1 = map(int, z["tapes"][i, t])
            _, x, h = descriptions[t]
            for k, agent in enumerate(group):
                event, log = agent.choose(
                    (m, x, h),
                    int(z["ctx"][t]),
                    z["gap"][t],
                    lambda j: (u, v)[j],
                    lambda j: (c0, c1)[j],
                    int(z["tie"][t]),
                    (z["rates"][i, t], int(z["states"][i, t, 1]))
                    if agent.name == "oracle"
                    else None,
                )
                events[i, t, k] = event
                if k == 0:
                    traces[i, t] = log
                agent.observe(z["cache"][t, :2])
        snapshots.append(snaps)
    z.update(events=events, traces=traces, snapshots=np.array(snapshots))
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
