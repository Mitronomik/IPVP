"""17C. Search all archive sources when proposing one changed block, at full cost."""

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse
import json
import numpy as np
from agent17 import Graph, design, forward_cost, loss, rng, RATE
from world17 import SEEDS, Stream, network
from trial17 import record, FIELDS
from measure17 import data
from audit17 import inspect
from strong17 import Strong

NAMES = ("online", "frozen", "nearest_online", "nearest_frozen")


class Broad(Strong):
    def menu(self, x, y):
        candidates = super().menu(x, y)
        if not self.bank:
            return candidates
        # The nearest was evaluated in the parent and is charged there.
        near = candidates[0][0].src
        best = float("inf")
        first = near[0] if near else self.t + 1
        if 2 in candidates:
            g = candidates[2][0]
            self.pay(forward_cost(len(x), g.width))
            best = loss(g.predict(x), y)
        for s, g in self.bank:
            if near and s == near[0]:
                continue
            self.pay(forward_cost(len(x), g.width))
            h = design(x, g)
            residual = y - h @ g.w
            for i in range(len(g.keys)):
                sl = slice(4 + 2 * i, 6 + 2 * i)
                goal = residual + h[:, sl] @ g.w[sl]
                w = self.least(h[:, sl], goal)
                err = loss(h[:, sl] @ w, goal)
                if (err, s) < (best, first):
                    best, first = err, s
                    mat = g.w.copy()
                    mat[sl] = w
                    src = tuple(0 if q == i else s for q in range(len(g.keys)))
                    candidates[2] = (Graph(g.keys, mat, src, g.edge), 2)
        return candidates


def factory(name, net, seed):
    if name.startswith("nearest_"):
        return Strong(name.removeprefix("nearest_"), net, seed)
    return Broad(name, net, seed)


def run(folder, seed, verify):
    net = network(seed)
    records = {}
    for i in range(12):
        world = Stream(seed + 900 + i, "mixed")
        z = record(world, net, NAMES, factory)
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


def stats(m, e, actions, kinds, seed):
    idx = rng(seed, 215).integers(len(m), size=(5000, len(m)))
    d = {k: m[:, :, i] for i, k in enumerate(FIELDS)}
    mask = kinds[:, 14:] == 3
    assert (mask.sum(axis=1) == 2).all()
    local = np.stack(
        [e[:, p, 14:][mask].reshape(len(m), 2).mean(1) for p in range(4)], 1
    )
    out = {}
    for p, name in enumerate(NAMES):
        choices = actions[:, p, 14:][mask]
        out[name] = dict(
            local=float(local[:, p].mean()),
            early=float(d["early"][:, p].mean()),
            life=float(d["life"][:, p].mean()),
            repairs=int(choices[:, 2].sum()),
            decisions=int(choices.sum()),
            fraction=float(d["used"][:, p].sum() / (RATE * d["steps"][:, p].sum())),
            skips=int(d["skips"][:, p].sum()),
        )
    for name, p, q, v in [
        ("search", 0, 2, local),
        ("search_frozen", 1, 3, local),
        ("learning", 0, 1, d["early"]),
    ]:
        delta = v[:, q] - v[:, p]
        lo, hi = np.quantile(delta[idx].mean(1), [0.025, 0.975])
        relative = delta.mean() / v[:, q].mean()
        guard = (
            name == "learning"
            or d["life"][:, p].mean() <= 1.05 * d["life"][:, q].mean()
        )
        out[name] = dict(
            gain=float(delta.mean()),
            lo=float(lo),
            hi=float(hi),
            relative=float(relative),
            passed=bool(
                guard and lo > 0 and relative >= (0.05 if name == "learning" else 0.10)
            ),
        )
    return out


def report(folder=Path("repair")):
    out = {}
    all_data = []
    for seed in SEEDS:
        z = data(folder, seed, "mixed")
        out[seed] = stats(*z, seed)
        all_data.append(z)
    out["pooled"] = stats(*[np.concatenate(v) for v in zip(*all_data)], 17)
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
