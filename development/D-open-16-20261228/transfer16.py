"""16B. Same proposal, always veto weight import in rank."""

from pathlib import Path
import json
import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from agent16 import Agent, rng
from trial16 import trial, FIELDS, METRICS
from world16 import World, SEEDS, policy

GROUPS_B = ("learned", "rank", "scratch")


def factory(mode, net):
    if mode != "rank":
        return Agent(mode, net)
    frozen = {k: v.copy() for k, v in net.items()}
    frozen["c"].fill(0)
    frozen["e"][:] = [1, 0]
    return Agent("learned", frozen)


def run(seed, folder, verify):
    with np.load(f"raw/train{seed}.npz") as f:
        net = policy(f)
    data = {}
    for i in range(12):
        z = trial(World(seed + 8000 + i, "mix"), net, GROUPS_B, factory)
        assert not z["exam"][1:, :, FIELDS.index("borrowed")].any()
        assert not z["events"][z["events"][:, 0] == 1, 6].any()
        data.update({f"{i}_{k}": v for k, v in z.items()})
    path = folder / f"mix{seed}.npz"
    if verify:
        with np.load(path) as f:
            assert set(data) == set(f.files)
            for k, v in data.items():
                np.testing.assert_array_equal(v, f[k], strict=True)
    else:
        with path.open("xb") as f:
            np.savez_compressed(f, **data)
    print(path, len(data), flush=True)


def stats(m, e, s):
    a = m[:, :, METRICS.index("early")]
    ix = rng(s, 197).integers(len(m), size=(5000, len(m)))
    result = dict(early=a.mean(0).tolist(), life=m[:, :, 0].mean(0).tolist())
    for name, i, j in [("weights", 1, 0), ("priority", 2, 1), ("total", 2, 0)]:
        d = a[:, i] - a[:, j]
        lo, hi = np.quantile(d[ix].mean(1), [0.025, 0.975])
        result[name] = dict(
            diff=float(d.mean()),
            lo=float(lo),
            hi=float(hi),
            relative=float(d.mean() / a[:, i].mean()),
            support=bool(lo > 0),
        )
    for k in (
        "borrowed",
        "correct",
        "kept",
        "stale",
        "repaired",
        "assembled",
        "two_sources",
    ):
        result[k] = int(e[:, 0, :, FIELDS.index(k)].sum())
    return result


def report(folder=Path("transfer")):
    from measure16 import data

    rows = {}
    pooled = []
    for seed in SEEDS:
        m, e = data(folder, seed, "mix")
        rows[seed] = stats(m, e, seed)
        pooled.append((m, e))
    rows["pooled"] = stats(*[np.concatenate(v) for v in zip(*pooled)], 16)
    return json.dumps(rows, indent=2, allow_nan=False) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if not args.verify:
        args.folder.mkdir(exist_ok=False)
    with ProcessPoolExecutor(3) as pool:
        jobs = [pool.submit(run, s, args.folder, args.verify) for s in SEEDS]
        for j in jobs:
            j.result()
    text = report(args.folder)
    path = args.folder / "summary.json"
    if args.verify:
        assert path.read_text() == text
    else:
        path.write_text(text)
