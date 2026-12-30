"""17B. Only the starting score changes. No state transferred from 17A."""

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse
import json
import numpy as np
from agent17 import Adaptive, GROUPS
from world17 import SEEDS, Stream, network
from trial17 import record
from measure17 import data, analyze
from audit17 import inspect


class Strong(Adaptive):
    @staticmethod
    def prior(raw, ratio):
        return raw - 2 * np.log(np.maximum(0.1, 1 - ratio))


def run(folder, seed, verify):
    net = network(seed)
    records = {}
    for i in range(12):
        world = Stream(seed + 500 + i, "mixed")
        z = record(world, net, GROUPS[:3], Strong)
        inspect(z, world)
        records.update({f"{i}_{k}": v for k, v in z.items()})
    path = folder / f"mixed{seed}.npz"
    if verify:
        with np.load(path) as f:
            assert set(records) == set(f.files)
            for k, v in records.items():
                np.testing.assert_array_equal(v, f[k], strict=True)
    else:
        with path.open("xb") as f:
            np.savez_compressed(f, **records)
    print(path, len(records), flush=True)


def report(folder=Path("strong")):
    out = {}
    all_data = []
    for seed in SEEDS:
        z = data(folder, seed, "mixed")
        out[seed] = analyze(*z, seed)
        all_data.append(z)
    out["pooled"] = analyze(*[np.concatenate(v) for v in zip(*all_data)], 17)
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
