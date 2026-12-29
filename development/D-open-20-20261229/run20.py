"""Paired trials. No supervisor or target reaches the search controller."""

from pathlib import Path
import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from agent20 import Window, Ranker, rng
from world20 import SEEDS, TRAIN, book, history, stream

GROUPS = ("learned", "global", "random", "frozen", "shuffled", "alone", "full", "base")
FIELDS = (
    "mse",
    "recall",
    "both",
    "correct",
    "strict",
    "best_single",
    "modules",
    "width",
    "search_cost",
    "harm",
)
WIDTH = 30


def code(keys, words):
    a = np.full((2, 2), -1, np.int16)
    for j, (w, k) in enumerate(keys):
        a[j] = [words.index(w) if w in words else -2, k]
    return a


def pad(ids):
    return np.array(ids + [-1] * (3 - len(ids)), np.int16)


def weights(g):
    return np.pad(g.weights, ((0, WIDTH - len(g.weights)), (0, 0)))


def train(seed, words, t, models, x, y):
    w = Window(words, x[:48], y[:48])
    r = rng(seed, 506, t)
    explore = r.random() < 0.25
    random = r.choice(len(words), 3, replace=False).tolist()
    perm = rng(seed, 507, t).permutation(3)
    records = []
    for j, a in enumerate(models):
        ids = random if explore else a.retrieve(w)
        g, _, each, cost = w.search(ids)
        gain = w.feedback(each, x[48:64], y[48:64])
        a.update(w.features[ids], gain[perm] if j else gain)
        records.append(
            dict(seen=ids, gains=gain, chosen=code(g.keys, words), cost=cost)
        )
        if not j:
            primary = weights(g)
    return dict(
        **{k: np.asarray([v[k] for v in records]) for k in records[0]},
        probe=explore,
        permutation=perm.astype(np.int8),
        graph=primary,
    )


def evaluate(w, models, truth, x, target, seed, t):
    words = w.words
    n = min(len(words), 3)
    menu = [
        models[0].retrieve(w),
        list(range(n)),
        rng(seed, 508, t).choice(len(words), n, replace=False).tolist(),
        np.argsort(-w.features[:, 1], kind="stable")[:3].tolist(),
        models[1].retrieve(w),
    ]
    menu.extend([menu[0], w.exhaustive(), []])

    def mse(g):
        return float(np.mean((g.predict(x) - target) ** 2))

    empty = mse(w.fit(()))
    cache = {}
    rows = []
    out = []
    best = 0.0
    for j, ids in enumerate(menu):
        if tuple(ids) not in cache:
            cache[tuple(ids)] = w.search(ids)
        g, alone, _, cost = cache[tuple(ids)]
        if GROUPS[j] == "alone":
            g = alone
        if not j:
            best = min([empty] + [mse(w.fit(((i, k),))) for i in ids for k in range(4)])
            primary = weights(g)
        loss = mse(g)
        recalled = sum(word in [words[i] for i in ids] for word, _ in truth)
        exact = bool(truth) and set(g.keys) == set(truth)
        strict = j == 0 and len(truth) == 2 and exact and best - loss >= 0.02
        rows.append(
            [
                loss,
                recalled / max(1, len(truth)),
                int(bool(truth) and recalled == len(truth)),
                int(exact),
                int(strict),
                best if j == 0 else 0.0,
                len(g.keys),
                len(g.weights),
                cost,
                loss - empty,
            ]
        )
        out.append(code(g.keys, words))
    return dict(
        metrics=np.array(rows),
        ids=np.stack(list(map(pad, menu))),
        active=np.stack(out),
        truth=code(truth, words),
        output=primary,
        entries=len(words),
        prefixes=len(w.cache),
    )


def stack(rows):
    return {k: np.stack([r[k] for r in rows]) for k in rows[0]}


def life(s, i):
    seed = s + 100 + i
    words = book(s, i)
    models = [Ranker(seed), Ranker(seed)]
    log = []
    snapshots = []
    test = []
    for t, (kind, keys, x, y, target) in enumerate(stream(seed, words)):
        if t < TRAIN:
            log.append(
                dict(
                    train(seed, words, t, models, x, y),
                    kind=kind,
                    law=code(keys, words),
                )
            )
            if (t + 1) % 20 == 0:
                snapshots.append(np.stack([a.w for a in models]))
        else:
            row = evaluate(
                Window(words, x[:48], y[:48]), models, keys, x[64:], target, seed, t
            )
            test.append(dict(row, kind=kind))
    return {
        **stack(log),
        **{"test_" + k: v for k, v in stack(test).items()},
        "hidden": models[0].hidden,
        "checkpoints": np.stack(snapshots),
        "inverse": np.stack([a.p for a in models]),
    }


def restore(z, i):
    return [
        Ranker.load([z["hidden"][i], z["checkpoints"][i, -1, j], z["inverse"][i, j]])
        for j in range(2)
    ]


def replay(s, i, z):
    models = restore(z, (i + 1) % 10)
    rows = []
    for j, (words, keys, x, y, test, target) in enumerate(history(s, i)):
        w = Window(words, x, y, 12)
        row = evaluate(w, models, keys, test, target, s + 100 + i, j)
        rows.append(
            dict(
                row,
                vocabulary=np.array(words + [""] * (48 - len(words)), dtype="U13"),
                known=keys[0][0] in words,
            )
        )
    return stack(rows)


def run(folder, s, verify, mode):
    if mode == "main":
        data = stack([life(s, i) for i in range(10)])
    else:
        with np.load(folder / f"main{s}.npz") as f:
            z = {k: f[k] for k in ("hidden", "checkpoints", "inverse")}
        data = stack([replay(s, i, z) for i in range(10)])
    path = folder / f"{mode}{s}.npz"
    if verify:
        with np.load(path, allow_pickle=False) as f:
            assert set(data) == set(f.files)
            for k, v in data.items():
                np.testing.assert_array_equal(v, f[k], strict=True)
    else:
        with path.open("xb") as f:
            np.savez_compressed(f, **data)
    print(path, len(data), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if not args.verify:
        args.folder.mkdir(exist_ok=False)
    with ProcessPoolExecutor(3) as pool:
        for mode in ("main", "history"):
            jobs = [pool.submit(run, args.folder, s, args.verify, mode) for s in SEEDS]
            for j in jobs:
                j.result()
