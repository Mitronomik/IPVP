"""No execution state or learned numeric data is transferred. Only ordered strings."""

from pathlib import Path
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
from agent19 import Builder, matched, rng, SLOTS, RATE
from world19 import SEEDS, World
from trial19 import record, FIELDS
from measure19 import data, ci

NAMES = ("own", "matched", "donor", "single")


def repertoires(seed):
    with np.load(f"raw/mixed{seed}.npz") as f:
        return [json.loads(f[f"{i}_bank"].tobytes())["0"][0] for i in range(10)]


def menus(seed):
    books = repertoires(seed)
    out = []
    for i, book in enumerate(books):
        own = book[:SLOTS]
        random = matched(rng(seed, i, 416), own)
        donor = matched(rng(seed, i, 417), own, books[(i + 1) % 10])
        assert all(
            list(map(len, seq)) == list(map(len, own)) for seq in (random, donor)
        )
        out.append([own, random, donor, []])
    return out


def run(folder, seed, verify):
    library = menus(seed)
    for name, offset in (("linked", 500), ("unrelated", 900)):
        records = {}
        for i, menu in enumerate(library):
            w = World(
                seed + offset + i, source=(seed + 100 + i if offset == 500 else None)
            )
            agents = [Builder("fixed", w.seed, words) for words in menu]
            row = record(w, agents)
            assert all(not a.book and a.monitor.updates == 0 for a in agents)
            records.update({f"{i}_{k}": v for k, v in row.items()})
        path = folder / f"{name}{seed}.npz"
        if verify:
            with np.load(path) as f:
                assert set(records) == set(f.files)
                for k, v in records.items():
                    np.testing.assert_array_equal(v, f[k], strict=True)
        else:
            with path.open("xb") as f:
                np.savez_compressed(f, **records)
        print(path, len(records), flush=True)


def matrix(folder, seed, mode):
    m, _ = data(folder, seed, mode)
    with np.load(folder / f"{mode}{seed}.npz") as f:
        early = np.stack([f[f"{i}_early"].mean(1) for i in range(10)])
    return np.concatenate([m, early[:, :, None]], axis=2)


def stats(a, b, seed):
    idx = rng(seed, 418).integers(len(a), size=(5000, len(a)))
    result = {}
    for mode, m in (("linked", a), ("unrelated", b)):
        out = {}
        for p, name in enumerate(NAMES):
            x = m[:, p, -1]
            val = ci(x - m[:, 0, -1], idx)
            out[name] = dict(
                early=float(x.mean()),
                life=float(m[:, p, 0].mean()),
                gain=val,
                relative=val[0] / float(x.mean()),
                skips=int(m[:, p, FIELDS.index("skips")].sum()),
                fraction=float(m[:, p, 2].sum() / (RATE * m[:, p, 3].sum())),
            )
        result[mode] = out
    result["specificity"] = ci(
        (a[:, 1, -1] - a[:, 0, -1]) - (b[:, 1, -1] - b[:, 0, -1]), idx
    )
    result["criteria"] = dict(
        transfer=all(
            result["linked"][k]["relative"] >= 0.05
            and result["linked"][k]["gain"][1] > 0
            for k in ("matched", "donor")
        ),
        specific=result["specificity"][1] > 0,
    )
    return result


def report(folder=Path("transfer")):
    out = {}
    pooled = []
    for seed in SEEDS:
        z = [matrix(folder, seed, k) for k in ("linked", "unrelated")]
        out[seed] = stats(*z, seed)
        pooled.append(z)
    out["pooled"] = stats(*[np.concatenate(v) for v in zip(*pooled)], 19)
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
        assert path.read_text() == text
    else:
        path.write_text(text)
