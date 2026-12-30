"""20C: evaluate a second program by its incremental gain over a fixed first choice."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np
from agent20 import Ranker, Window, correlation, rng
from world20 import TRAIN, SEEDS, KINDS, book, stream
from run20 import code, weights, stack
from measure20 import interval

NAMES = ("learned", "frozen", "shuffled", "residual")
FIELDS = ("mse", "both", "correct", "strict", "best", "width", "search_cost")


def context(w):
    v = np.stack([m[:, :, -1] for m in w.cols])
    corr = correlation(v, w.y)
    i, j = np.unravel_index(corr.argmax(), corr.shape)
    u = v[i, j]
    residual = w.y - np.outer(u, u @ w.y) / (u @ u + 1e-10)
    r = correlation(v, residual).max(1)
    c = corr.max(1)
    shared = correlation(v, u[:, None]).max(1)
    f = np.column_stack(
        [
            np.ones(len(c)),
            c,
            c * c,
            r,
            r * r,
            shared,
            shared**2,
            c * shared,
            c * r,
            r * shared,
            corr[i, j] * c,
            corr[i, j] * r,
            corr[i, j] * shared,
            r - c,
            w.lengths / 8,
        ]
    )
    return int(i), f


def pick(i, score):
    return [i] + [int(j) for j in np.argsort(-score, kind="stable") if j != i][:2]


def paired_feedback(w, ids, x, y):
    # Reuse the same 36 candidate structures as in the detailed screen.
    def error(seq):
        values, _ = w.scores(seq)
        return ((w.fit(seq[int(values.argmin())]).predict(x) - y) ** 2).mean()

    i = ids[0]
    anchor = error([((i, j),) for j in range(4)])
    return anchor - np.array(
        [
            error([((i, j), (k, axis)) for j in range(4) for axis in range(4)])
            for k in ids[1:]
        ]
    )


def life(s, b):
    seed = s + 500 + b
    words = book(s, b)
    agents = [Ranker(seed), Ranker(seed)]
    log = []
    test = []
    states = []
    for t, (kind, truth, x, y, target) in enumerate(stream(seed, words)):
        w = Window(words, x[:48], y[:48])
        i, f = context(w)
        p, q = [pick(i, a.scores(f)) for a in agents]
        if t < TRAIN:
            r = rng(seed, 511, t)
            probe = r.random() < 0.25
            if probe:
                p = q = pick(i, r.random(len(words)))
            perm = rng(seed, 512, t).permutation(2)
            observed = []
            chosen = []
            costs = []
            for j, (a, ids) in enumerate(zip(agents, [p, q])):
                g, _, _, cost = w.search(ids)
                gain = paired_feedback(w, ids, x[48:64], y[48:64])
                a.update(f[ids[1:]], gain[perm] if j else gain)
                observed.append(gain)
                chosen.append(code(g.keys, words))
                costs.append(cost)
                if j == 0:
                    primary = weights(g)
            log.append(
                dict(
                    seen=np.array([p, q], np.int16),
                    gains=observed,
                    probe=probe,
                    permutation=perm,
                    chosen=chosen,
                    graph=primary,
                    cost=costs,
                    law=code(truth, words),
                )
            )
            if (t + 1) % 20 == 0:
                states.append(np.stack([a.w for a in agents]))
            continue

        def error(g):
            return float(np.mean((g.predict(x[64:]) - target) ** 2))

        menus = [p, pick(i, f[:, 1]), q, pick(i, f[:, 3])]
        decisions = []
        metrics = []
        for j, ids in enumerate(menus):
            g, _, _, cost = w.search(ids)
            if j == 0:
                primary = weights(g)
            mse = error(g)
            best = min(
                [error(w.fit(()))]
                + [error(w.fit(((k, axis),))) for k in ids for axis in range(4)]
            )
            both = bool(truth) and all(ww in [words[k] for k in ids] for ww, _ in truth)
            correct = bool(truth) and set(g.keys) == set(truth)
            strict = len(truth) == 2 and correct and best - mse >= 0.02
            decisions.append(code(g.keys, words))
            metrics.append([mse, both, correct, strict, best, len(g.weights), cost])
        test.append(
            dict(
                metrics=metrics,
                active=decisions,
                kind=kind,
                truth=code(truth, words),
                ids=np.array(menus, np.int16),
                output=primary,
            )
        )
    return {
        **stack(log),
        **stack(test),
        "hidden": agents[0].hidden,
        "checkpoints": np.stack(states),
        "inverse": np.stack([a.p for a in agents]),
    }


def stats(m, kind, s):
    idx = rng(s, 513).integers(len(m), size=(5000, len(m)))
    out = {}
    for k, key in enumerate((*KINDS, "combined")):
        v = m[kind == k if k < 4 else kind < 2].reshape(len(m), -1, 4, len(FIELDS))
        row = {}
        for i, name in enumerate(NAMES):
            rec = dict(zip(FIELDS, v[:, :, i].mean((0, 1)).tolist()))
            rec["gain"] = interval((v[:, :, i, 0] - v[:, :, 0, 0]).mean(1), idx)
            rec["relative"] = rec["gain"][0] / max(rec["mse"], 1.0e-12)
            row[name] = rec
        out[key] = row
    pair = out["pair"]

    def wins(k):
        return pair[k]["relative"] >= 0.05 and pair[k]["gain"][1] > 0

    out["criteria"] = dict(
        improve=wins("frozen")
        and wins("shuffled")
        and pair["learned"]["both"] >= pair["frozen"]["both"]
        and out["combined"]["residual"]["relative"] >= -0.05,
        beat_residual=wins("residual"),
    )
    return out


def report(folder=Path("complement")):
    out = {}
    allrows = []
    for s in SEEDS:
        with np.load(folder / f"extra{s}.npz") as f:
            m, k = f["metrics"], f["kind"]
        allrows.append((m, k))
        out[s] = stats(m, k, s)
    out["pooled"] = stats(*[np.concatenate(q) for q in zip(*allrows)], 20)
    return json.dumps(out, indent=2, allow_nan=False) + "\n"


def run(folder, s, verify):
    z = stack([life(s, b) for b in range(10)])
    path = folder / f"extra{s}.npz"
    if verify:
        with np.load(path) as f:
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
    with ProcessPoolExecutor(3) as pool:
        jobs = [pool.submit(run, args.folder, s, args.verify) for s in SEEDS]
        for j in jobs:
            j.result()
    text = report(args.folder)
    path = args.folder / "summary.json"
    if args.verify:
        assert text == path.read_text()
    else:
        path.write_text(text)
