"""21B. Learn a six-output routing layer from benefits of two reads per query."""

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse
import json
import numpy as np
from agent21 import Memory, Window, rng
from world21 import SEEDS
from world19 import mean, unit
from agent20 import BASE, solve

N = 6
TEST = 120
AFTER = 240
GROUPS = ("learned", "stuck", "shuffled", "healthy", "original", "rollback")
FIELDS = ("hit", "mse", "first", "probe", "raw_first", "raw_probe", "query")


class Router:
    def __init__(self):
        self.w = 0.6 * np.eye(N)

    def choose(self, query, uniform):
        first = int(self.w[query].argmax())
        return [first, uniform + int(uniform >= first)]

    def update(self, query, ids, gains):
        self.w[query, ids] += 0.45 * (gains - self.w[query, ids])


def problem(seed, t, words):
    r = rng(seed, 611, t)
    key = int(r.integers(N))
    word = words[key]
    x = r.uniform(-1, 1, (192, 4))
    mat = np.stack(
        [unit(r, 2) * (0.2 if j < len(word) - 1 else 1.0) for j in range(len(word))]
    )
    target = mean(x, word, int(r.integers(4)), r.normal(0, 0.27, (4, 2)), mat)
    y = target[:64] + r.normal(0, 0.06, (64, 2))
    w = Window(words, x[:48], y[:48])
    query = int(w.features[:, 1].argmax())
    design = BASE.features(x)
    base = float(np.mean((design[48:64] @ solve(design[:48], y[:48]) - y[48:]) ** 2))
    return key, x, target, y, w, query, base


def episode(seed, t, words, agents, permutation, train):
    key, x, target, y, w, query, base = problem(seed, t, words)
    r = rng(seed, 612, t)
    uniform = int(r.integers(N - 1))
    shuffle = r.permutation(2)
    decisions = [a.choose(query, uniform) for a in agents]
    cache = {}

    def read(record):
        if record not in cache:
            candidates = [((record, h),) for h in range(4)]
            val, _ = w.scores(candidates)
            g = w.fit(candidates[int(val.argmin())])
            observed = float(np.mean((g.predict(x[48:64]) - y[48:]) ** 2))
            clean = float(np.mean((g.predict(x[64:]) - target[64:]) ** 2))
            cache[record] = (observed, clean)
        return cache[record]

    rows = []
    for i, ids in enumerate(decisions):
        mapping = permutation if i < 3 else np.arange(N)
        retrieved = mapping[ids]
        pair = [read(j) for j in retrieved]
        observed = np.array([p[0] for p in pair])
        signal = np.clip((base - observed) / max(base, 0.01), -1.0, 1.0)
        if train and i in (0, 2, 3):
            agents[i].update(query, ids, signal[shuffle] if i == 2 else signal)
        rows.append([retrieved[0] == key, pair[0][1], *ids, *observed, query])
    return np.array(rows), key, base, shuffle


def life(seed, words):
    r = rng(seed, 613)
    onset = int(r.integers(40, 61))
    identity = np.arange(N)
    p = r.permutation(N)
    while np.any(p == identity):
        p = r.permutation(N)
    agents = [Router() for _ in range(5)]
    rows = []
    history = []
    for t in range(onset + AFTER + TEST):
        train = t < onset + AFTER
        if not train and len(agents) == 5:
            agents.append(agents[0])
        data, key, base, shuffle = episode(
            seed, t, words, agents, p if t >= onset else identity, train
        )
        if train:
            history.append(np.stack([agents[i].w.copy() for i in (0, 2, 3)]))
        rows.append((data, key, base, shuffle))
    return dict(
        onset=onset,
        mapping=p,
        train=np.stack([z[0] for z in rows[:-TEST]]),
        test=np.stack([z[0] for z in rows[-TEST:]]),
        labels=np.array([z[1] for z in rows], np.int8),
        base=np.array([z[2] for z in rows]),
        permutation=np.stack([z[3] for z in rows]),
        weights=np.stack(history)[9::10],
        final=np.stack(history)[-1],
    )


def run(folder, s, verify):
    for i in range(10):
        z = life(s + 900 + i, Memory.saved(s - 100000, i).words[:N])
        path = folder / f"route{s+900+i}.npz"
        if verify:
            with np.load(path) as f:
                assert set(z) == set(f.files)
                for k, v in z.items():
                    np.testing.assert_array_equal(v, f[k], strict=True)
        else:
            with path.open("xb") as f:
                np.savez_compressed(f, **z)
    print(s, len(z) * 10, flush=True)


def stats(test, links, curve, seed):
    idx = rng(seed, 614).integers(len(test), size=(5000, len(test)))
    out = {}
    for j, key in enumerate(GROUPS):
        diff = test[:, j, 1] - test[:, 0, 1]
        mse = float(test[:, j, 1].mean())
        out[key] = dict(
            hit=float(test[:, j, 0].mean()),
            mse=mse,
            gain=[
                float(diff.mean()),
                *np.quantile(diff[idx].mean(1), [0.025, 0.975]).tolist(),
            ],
            relative=float(diff.mean()) / mse,
        )
    out["links"] = links.mean(0).tolist()
    out["curve"] = curve.mean(0).tolist()
    out["criteria"] = dict(
        links=out["links"][0] >= 0.75,
        hit=out["learned"]["hit"] >= 0.7,
        error=all(
            out[k]["relative"] >= 0.2 and out[k]["gain"][1] > 0
            for k in ("stuck", "shuffled")
        ),
        stable=out["healthy"]["hit"] >= out["original"]["hit"] - 0.05,
    )
    return out


def report(folder=Path("address")):
    out = {}
    series = []
    for s in SEEDS:
        items = []
        for i in range(10):
            with np.load(folder / f"route{s+900+i}.npz") as f:
                dest = f["final"].argmax(2)
                links = np.stack(
                    [f["mapping"][dest[0]], f["mapping"][dest[1]], dest[2]]
                ) == np.arange(N)
                curve = f["train"][-AFTER:, :, 0].reshape(6, 40, 5).mean(1)
                items.append([f["test"][:, :, :2].mean(0), links.mean(1), curve])
        data = [np.stack(v) for v in zip(*items)]
        out[s] = stats(*data, s)
        series.append(data)
    out["pooled"] = stats(*[np.concatenate(v) for v in zip(*series)], 21)
    return json.dumps(out, indent=2, allow_nan=False) + "\n"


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
