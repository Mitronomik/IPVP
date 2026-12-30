"""19C. Independent input streams, identical primitive counts, reversed order."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np
from agent19 import Builder, rng, RATE
from world19 import World, SEEDS
from trial19 import record
from transfer19 import menus
from measure19 import ci
from audit19 import check


def run(folder, seed, verify):
    records = {}
    for i, (own, *_) in enumerate(menus(seed)):
        w = World(seed + 1300 + i, source=seed + 100 + i)
        pair = [own, [word[::-1] for word in own]]
        agents = [Builder("fixed", w.seed, words) for words in pair]
        row = record(w, agents)
        assert all(not a.book and a.monitor.updates == 0 for a in agents)
        check(w, row, pair)
        records.update({f"{i}_{k}": v for k, v in row.items()})
    path = folder / f"paired{seed}.npz"
    if verify:
        with np.load(path, allow_pickle=False) as f:
            assert set(records) == set(f.files)
            for k, v in records.items():
                np.testing.assert_array_equal(v, f[k], strict=True)
    else:
        with path.open("xb") as f:
            np.savez_compressed(f, **records)
    print(path, len(records), flush=True)


def stats(m, words, seed):
    idx = rng(seed, 419).integers(len(m), size=(5000, len(m)))
    diff = ci(m[:, 1, -1] - m[:, 0, -1], idx)
    rel = diff[0] / float(m[:, 1, -1].mean())
    return dict(
        early=m[:, :, -1].mean(0).tolist(),
        life=m[:, :, 0].mean(0).tolist(),
        fraction=(m[:, :, 2].sum(0) / (RATE * m[:, :, 3].sum(0))).tolist(),
        words=len(words),
        unchanged=sum(w == w[::-1] for w in words),
        gain=diff,
        relative=rel,
        passes=rel >= 0.05 and diff[1] > 0,
    )


def report(folder=Path("order")):
    out, all_m, all_words = {}, [], []
    for seed in SEEDS:
        words = [w for own, *_ in menus(seed) for w in own]
        with np.load(folder / f"paired{seed}.npz") as f:
            m = np.stack(
                [
                    np.column_stack((f[f"{i}_metrics"], f[f"{i}_early"].mean(1)))
                    for i in range(10)
                ]
            )
        out[seed] = stats(m, words, seed)
        all_m.append(m)
        all_words.extend(words)
    out["pooled"] = stats(np.concatenate(all_m), all_words, 19)
    return json.dumps(out, indent=2, allow_nan=False) + "\n"


if __name__ == "__main__":
    p = ArgumentParser()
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
        assert path.read_text() == text
    else:
        path.write_text(text)
