"""Private simulator. Stratified noisy witnesses and two possible lineage keys."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path
import numpy as np
from agent30 import (
    JOBS,
    N,
    PRICES,
    PATHS,
    METHODS,
    backbone,
    legacy,
    bundle_id,
    rng,
    world,
    save,
    source,
    timeline,
    describe,
    likelihood,
    Strategy,
    learn,
    UNIT,
    sigmoid,
    risk,
)

WIDTHS = ((4, 3, 2, 1, 1, 1), (5, 4, 3, 2, 1, 1))
SETS = {
    (o, r): [
        s for s in combinations(range(6), r) if sum(w[i] for i in s) == sum(w) - w[0]
    ]
    for o, w in enumerate(WIDTHS)
    for r in (3, 4, 5)
}


def messages(rand, major, counts, other=0):
    w = WIDTHS[other]
    votes = np.full(sum(w), major, np.int8)
    votes[: w[0]] = 1 - major
    rand.shuffle(votes)
    rows = np.empty((len(votes), 3), np.int8)
    rows[:, 0] = votes
    for j, count in enumerate(counts, 1):
        possible = SETS[other, count]
        keep = possible[int(rand.integers(len(possible)))]
        labels = rand.permutation(6)
        for hit in (False, True):
            indices = [i for i in range(6) if (i in keep) == hit]
            ids = np.repeat(labels[indices], np.array(w)[indices])
            rand.shuffle(ids)
            rows[(votes == major) == hit, j] = ids
    return rows


def task_record(seed, t, pred):
    r = rng(seed, 303, t)
    majority = int(r.integers(2))
    counts = r.choice([3, 4, 5], 2, p=[0.4, 0.2, 0.4])
    rows = messages(r, majority, counts)
    other = messages(r, majority, counts, 1)
    price = int(r.choice(PRICES))
    wrong = r.random() < likelihood(counts)
    target = majority ^ wrong.astype(int)
    noise = r.normal(0, 0.06, (20, 2))
    gap = float(np.mean((pred[0, :48] - pred[1, :48]) ** 2))
    cached = []
    for j in target:
        feedback = ((pred[:, 48:64] - pred[j, 48:64] - noise[:16]) ** 2).mean((1, 2))
        paid = ((pred[:, 192:] - pred[j, 192:] - noise[16:]) ** 2).mean((1, 2))
        clean = ((pred[:, 64:192] - pred[j, 64:192]) ** 2).mean((1, 2))
        cached.append([*feedback, *paid, *clean])
    return rows, other, price, gap, np.array(cached), r.random(), target


def probe(cache, majority, u, good, channel, ood):
    if good == channel:
        return int(cache[3] < cache[2])
    return int(majority ^ (u < (5 / 16 if ood else 1 / 3)))


def train(seed, field, good, out):
    s = seed + 700000
    words, _, layouts, *_ = world(s)
    choice = rng(s, 304).integers(2, size=6 * N)
    data = []
    for i in range(6):
        a, w, _ = backbone(seed)
        plan, _ = timeline(s, i)
        for t in range(N):
            pos = i * N + t
            move, rec, pack = source(s, words, pos, a, layouts[plan[t]], w)
            rows, _, price, gap, caches, u, _ = task_record(s, pos, pack[0])
            m, x, counts = describe(rows)
            actual = caches[field]
            reply = probe(actual, m, u, good, choice[pos], False)
            data.append(
                (
                    move,
                    rec,
                    plan[t],
                    rows,
                    price,
                    gap,
                    m,
                    x,
                    counts,
                    choice[pos],
                    reply,
                    int(actual[1] < actual[0]),
                    actual[:2],
                )
            )
        save(out, f"train{i}", a)
    out["trainwords"] = np.array(words)
    keys = "moves records layout rows price gap m x r choice probe delayed loss".split()
    for key, v in zip(keys, zip(*data), strict=True):
        out["t" + key] = np.array(v)
    return learn(seed, out)


def states(field, good, cut, back):
    result = np.empty((len(PATHS), N, 2), np.int8)
    result[:] = field, good
    for r, name in enumerate(PATHS):
        end = back if name == "R" else N
        if name in "DBRO":
            result[r, cut:end, 0] = 1 - field
        if name in "SBRO":
            result[r, cut:end, 1] = 1 - good
    return result


def pack_policy(a):
    return np.concatenate([w.ravel() for w in a.net] + [a.q, [a.prior]])


def matched(a, x, gaps):
    """Last-step offer, no feedback or changes to the agent."""
    p = risk(a.net, x if a.name != "blind" else np.zeros_like(x))
    return (p - sigmoid(a.q).min()) * gaps[:, None] > UNIT


def evaluate(z, bundles, old):
    pairs = np.array(
        [
            [[describe(x[x[:, 0] >= 0])[1] for x in pair] for pair in block]
            for block in z["twins"]
        ]
    )
    checkpoints = (0, int(z["cut"]), int(z["back"]), N)
    events = np.zeros((len(PATHS), N, len(METHODS), 3), np.int16)
    traces = np.empty((len(PATHS), N, 5))
    checks = np.empty((len(PATHS), 4, 5, N, 2), bool)
    weights = []
    regular = [describe(x) for x in z["rows"]]
    alternate = [describe(x) for x in z["alternate"]]
    for r, name in enumerate(PATHS):
        agents = [
            Strategy(key, bundles[bundle_id(key)], z["prior"], old) for key in METHODS
        ]
        ood = name == "O"
        group = []
        pairx = pairs[int(ood)]
        for t in range(N + 1):
            if t in checkpoints:
                group.append([pack_policy(a) for a in agents])
                for i, k in enumerate((0, 1, 2, 4, 5)):
                    checks[r, checkpoints.index(t), i] = matched(
                        agents[k], pairx, z["gap"]
                    )
            if t == N:
                break
            desc = (alternate if ood else regular)[t]
            field, good = z["states"][r, t]
            cache = z["cache"][t, field]

            def service(j):
                return probe(cache, desc[0], z["coin"][t], good, j, ood)

            for k, a in enumerate(agents):
                event, log = a.choose(
                    desc, z["gap"][t], z["price"][t], service, 5 / 16 if ood else 1 / 3
                )
                events[r, t, k] = event
                if k == 0:
                    traces[r, t] = log
                a.observe(cache[:2])
        weights.append(group)
    z.update(events=events, traces=traces, checks=checks, snapshots=np.array(weights))


def life(seed):
    a, w, _ = backbone(seed)
    field, good = map(int, rng(seed, 305).integers(2, size=2))
    cut = int(rng(seed, 306).integers(96, 129))
    back = int(rng(seed, 307).integers(208, 241))
    z = dict(
        field=field,
        good=good,
        cut=cut,
        back=back,
        states=states(field, good, cut, back),
    )
    bundles = train(seed, field, good, z)
    words, _, layouts, *_ = world(seed)
    plan, _ = timeline(seed, 6)
    data = []
    twins = [[], []]
    for t in range(N):
        move, record, pack = source(seed, words, t, a, layouts[plan[t]], w)
        trial = task_record(seed, t, pack[0])
        data.append((move, record, *trial))
        for o in (0, 1):
            pair = messages(
                rng(seed, 308, t, o), int(trial[0][:, 0].sum() > 6), (3, 5), o
            )
            block = np.full((2, 16, 3), -1, np.int8)
            block[0, : len(pair)] = pair
            block[1, : len(pair)] = pair[:, [0, 2, 1]]
            twins[o].append(block)
    keys = "moves records rows alternate price gap cache coin target".split()
    for key, vals in zip(keys, zip(*data), strict=True):
        z[key] = np.asarray(vals)
    save(z, "end", a)
    z.update(twins=np.array(twins), words=np.array(words), layouts=layouts, plan=plan)
    w20, V20, _ = legacy(seed)
    evaluate(z, bundles, (w20, V20, 1 - z["q0"]))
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
