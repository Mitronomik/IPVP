"""Private simulator. No true state or unpaid service result in Review."""

import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from agent32 import (
    PREV,
    JOBS,
    PATHS,
    METHODS,
    N,
    Review,
    advice,
    rng,
    backbone,
    world,
    timeline,
    source,
    save,
    load,
    describe,
    bellman,
)
from learn32 import train
from agent31 import PREV as SCHOOL
from trials30 import task_record, probe


def stop(p, q, g, c, v):
    return False, v > c


def broken_alt(p, q, g, c, v):
    return advice(p, q, g, c, v)[0], True


def both(p, q, g, c, v):
    return True, True


def control(name, t, c, d, e):
    if t < c or name == "A":
        return advice, False
    if name == "B":
        return broken_alt, False
    if name == "C":
        return both, True
    return stop, name == "G" or (
        name in ("D", "R", "P", "H") and t >= d and (name != "R" or t < e)
    )


def calibration(seed, t, pred):
    # Four independent tasks with random reference graphs. Each uses four
    # fresh noisy readings, disjoint from transfer, scoring and the live probe.
    r = rng(seed, 324, t)
    truth = r.integers(2, size=4)
    samples = r.integers(48, size=(4, 4))
    x = pred[:, samples, :]
    ref = x[truth, np.arange(4)] + r.normal(0, 0.06, (4, 4, 2))
    clean = np.mean((x - ref) ** 2, axis=(2, 3)).argmin(0)
    noisy = r.integers(2, size=4)
    return np.array([truth, clean, noisy], np.int8)


def args_for(seed, z):
    with np.load(SCHOOL / "raw" / f"life{seed-200000}.npz", allow_pickle=False) as old:
        V = bellman(old["gains0"], old["tprice"])
    return load(z, "net"), z["q"], load(z, "w"), V, z["actor"]


def life(seed):
    z = train(seed)
    parent = seed - 100000
    with np.load(PREV / "raw" / f"life{parent}.npz", allow_pickle=False) as f:
        for key in ["field", "good", "q"] + [
            name + str(i) for name in ("net", "w") for i in range(4)
        ]:
            z[key] = f[key]
    field, good = int(z["field"]), int(z["good"])
    a, old, _ = backbone(parent - 100000)
    a.seed = seed
    words, _, layouts, *_ = world(seed)
    plan, _ = timeline(seed, 6)
    c, d, e = map(int, rng(seed, 323).integers([64, 136, 212], [89, 161, 233]))
    z.update(
        words=np.array(words), layouts=layouts, plan=plan, cuts=np.array([c, d, e])
    )
    data = []
    for t in range(N):
        move, record, pack = source(seed, words, t, a, layouts[plan[t]], old)
        rows, _, price, gap, cache, u, target = task_record(seed, t, pack[0])
        m = describe(rows)[0]
        service = [probe(cache[field], m, u, good, j, False) for j in (0, 1)]
        data.append(
            (
                move,
                record,
                rows,
                price,
                gap,
                cache[field],
                target[field],
                service,
                int(u < 0.5),
                calibration(seed, t, pack[0]),
            )
        )
    for k, v in zip(
        "moves records rows price gap cache target service coin cal".split(),
        zip(*data),
        strict=True,
    ):
        z[k] = np.asarray(v)
    save(z, "end", a)
    args = args_for(seed, z)
    events = np.empty((len(PATHS), N, len(METHODS), 8), np.int16)
    traces = np.empty((len(PATHS), N, 8))
    states = []
    modes = np.zeros((len(PATHS), N, 3), np.int8)
    descs = list(map(describe, z["rows"]))
    for r, name in enumerate(PATHS):
        group = [Review(m, *args) for m in METHODS]
        snaps = []
        for t in range(N + 1):
            if t in (0, c, d, e, N):
                snaps.append([b.state() for b in group])
            if t == N:
                break
            propose, bad = control(name, t, c, d, e)
            fee = 3 if name == "H" else 1
            modes[r, t] = bad, fee, (advice, stop, broken_alt, both).index(propose)

            def service(j):
                return int(z["coin"][t] if bad else z["service"][t, j])

            for k, b in enumerate(group):

                def audit(j):
                    truth, normal, coin = z["cal"][t]
                    use_bad = bad and b.name != "sham"
                    err = truth != (coin if use_bad else normal)
                    return int(4 * err[0] if name == "P" else err.sum())

                event, log = b.choose(
                    descs[t],
                    z["gap"][t],
                    int(z["price"][t]),
                    service,
                    audit,
                    fee,
                    propose,
                )
                events[r, t, k] = event
                if k == 0:
                    traces[r, t] = log
                b.observe(z["cache"][t, :2])
        states.append(snaps)
    z.update(states=np.array(states), events=events, traces=traces, modes=modes)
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
