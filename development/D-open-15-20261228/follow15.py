"""15B. Rolling archive matching only. All other decision logic inherited."""

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse
import json
import numpy as np
from agent15 import Stream, POLICIES
from world15 import SEEDS, MODES, policy
from trial15 import run
from measure15 import analyze, one

GROUPS = POLICIES + ("original",)


class Recent(Stream):
    def recall(self, x, y):
        return super().recall(x[-6:], y[-6:])


def new_agent(name, net):
    return Stream("learned", net) if name == "original" else Recent(name, net)


def run_b(seed, folder, verify):
    with np.load(f"raw/train{seed}.npz") as f:
        net = policy(f)
    for mode in MODES:
        data = {}
        for i in range(10):
            z = run(seed + 6000 + i, mode, net, GROUPS, new_agent)
            data.update({f"{i}_{k}": v for k, v in z.items()})
        path = folder / f"{mode}{seed}.npz"
        if verify:
            with np.load(path, allow_pickle=False) as f:
                assert set(data) == set(f.files)
                for k, v in data.items():
                    np.testing.assert_array_equal(f[k], v, strict=True)
        else:
            with path.open("xb") as f:
                np.savez_compressed(f, **data)
        print(path, len(data), flush=True)


def correct(z, i):
    ids = {}
    labels = np.repeat(z["orders"], np.diff(z["cuts"]))
    count = 0
    for p, t, alarm, save, anchor, key in z["events"]:
        if p != i:
            continue
        if save >= 0:
            ids[save] = labels[anchor]
        if key >= 0:
            count += int(labels[t] == ids[key])
    return count


def summarize(records, seed):
    summary = analyze(records, seed, GROUPS)
    for mode in MODES:
        for p in GROUPS:
            summary[mode][p]["correct_calls"] = sum(
                r[mode][p]["correct_calls"] for r in records
            )
    if seed in SEEDS:
        a = summary["open"]["learned"]
        old = summary["open"]["original"]
        summary["retrieval"] = (
            summary["checks"]["reuse"]
            and old["early_gain"][1] > 0
            and a["first32"] <= 0.85 * old["first32"]
        )
    return summary


def report(folder):
    pooled = []
    summaries = {}
    for seed in SEEDS:
        runs = [{} for _ in range(10)]
        for mode in MODES:
            with np.load(folder / f"{mode}{seed}.npz", allow_pickle=False) as f:
                for i, r in enumerate(runs):
                    z = {
                        k.split("_", 1)[1]: f[k]
                        for k in f.files
                        if k.startswith(f"{i}_")
                    }
                    r[mode] = {
                        p: dict(**one(z, j), correct_calls=correct(z, j))
                        for j, p in enumerate(GROUPS)
                    }
        summaries[seed] = summarize(runs, seed)
        pooled.extend(runs)
    summaries["pooled"] = summarize(pooled, 15)
    return json.dumps(summaries, indent=2, allow_nan=False) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if not args.verify:
        args.folder.mkdir(exist_ok=False)
    with ProcessPoolExecutor(3) as pool:
        jobs = [pool.submit(run_b, seed, args.folder, args.verify) for seed in SEEDS]
        for j in jobs:
            j.result()
    data = report(args.folder)
    p = args.folder / "summary.json"
    if args.verify:
        assert data == p.read_text()
    else:
        p.write_text(data)
