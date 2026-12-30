"""Paired interventions. All path/time logic lives outside the agent."""

import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from agent31 import (
    PREV,
    JOBS,
    N,
    PATHS,
    METHODS,
    UNIT,
    Policy,
    load,
    backbone,
    train,
    rng,
    save,
    source,
    timeline,
    world,
    describe,
    bellman,
    standard,
)
from trials30 import task_record, probe


def stop(p, q, g, c):
    return False


def reverse(p, q, g, c):
    return standard(1 - p, q, g, c)


def intervene(name, t, cut, back, price):
    if t < cut:
        return standard
    if name in ("U", "G") or (name == "R" and t < back):
        return stop
    if name == "M":
        return lambda p, q, g, c: standard(p, q, g, UNIT * price)
    if name == "O":
        return reverse
    return standard


def snapshot(a):
    return np.concatenate([w.ravel() for w in a.net] + [a.q, a.gate, [a.last, a.left]])


def life(seed):
    parent = seed - 100000
    with np.load(PREV / "raw" / f"life{parent}.npz", allow_pickle=False) as archive:
        z = dict(archive)
    field, good = int(z["field"]), int(z["good"])
    net = load(z, "net0_")
    q = z["q0"]
    w, curve = train(seed, net, q, z)
    V = bellman(z["gains0"], z["tprice"])
    a, old, _ = backbone(parent)
    a.seed = seed
    words, _, layouts, *_ = world(seed)
    plan, _ = timeline(seed, 6)
    cut = int(rng(seed, 312).integers(80, 113))
    back = int(rng(seed, 313).integers(208, 241))
    out = dict(
        field=field,
        good=good,
        q=q,
        curve=curve,
        cut=cut,
        back=back,
        words=np.array(words),
        layouts=layouts,
        plan=plan,
    )
    for i in range(4):
        out[f"net{i}"] = net[i]
        out[f"w{i}"] = w[i]
    data = []
    for t in range(N):
        move, record, pack = source(seed, words, t, a, layouts[plan[t]], old)
        rows, _, price, gap, cache, u, target = task_record(seed, t, pack[0])
        data.append((move, record, rows, price, gap, cache, u, target))
    for k, v in zip(
        "moves records rows price gap cache coin target".split(),
        zip(*data),
        strict=True,
    ):
        out[k] = np.asarray(v)
    save(out, "end", a)
    shape = (len(PATHS), N, len(METHODS))
    events = np.empty((*shape, 5), np.int16)
    traces = np.empty((*shape, 8))
    states = []
    fields = np.full(shape[:2], field, np.int8)
    fields[PATHS.index("K"), cut:] = 1 - field
    desc = [describe(rows) for rows in out["rows"]]
    for r, name in enumerate(PATHS):
        group = [Policy(m, net, q, w, V) for m in METHODS]
        snaps = []
        for t in range(N + 1):
            if t in (0, cut, back, N):
                snaps.append([snapshot(b) for b in group])
            if t == N:
                break
            cache = out["cache"][t, fields[r, t]]
            price = int(out["price"][t])
            propose = intervene(name, t, cut, back, price)

            def service(j):
                u = out["coin"][t]
                if name == "G" and t >= cut:
                    return int(u < 0.5)
                return probe(cache, desc[t][0], u, good, j, False)

            for k, b in enumerate(group):
                event, log = b.choose(desc[t], out["gap"][t], price, service, propose)
                events[r, t, k] = event
                traces[r, t, k] = (*log, *b.observe(cache[:2]))
        states.append(snaps)
    out.update(events=events, traces=traces, states=np.array(states), fields=fields)
    return out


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
