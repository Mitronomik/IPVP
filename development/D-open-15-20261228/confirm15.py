"""15C. Verify first recall by its predictions, never by best-of-many."""

import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
from agent15 import predict, rng, loss
from diagnostic15 import states
from follow15 import new_agent
from measure15 import interval
from trial15 import run
from world15 import SEEDS, law, policy


def order(seed):
    r = rng(seed, 180)
    a, b = [r.permutation([1, 2, 3, 4, 6, 8]) for _ in range(2)]
    if a[-1] == b[0]:
        b[0], b[1] = b[1], b[0]
    return np.r_[a, b]


def inspect(z, seed):
    cuts, orders = z["cuts"], z["orders"]
    labels = np.repeat(orders, np.diff(cuts))
    params = {t: (keys, c) for t, keys, c in states(z["weights"])}
    x = rng(seed, 181).uniform(-1, 1, (256, 4))
    means = {k: law(seed, k, x) for k in sorted(set(orders))}
    saved = {}
    calls = []
    for group, t, alarm, k, anchor, key in z["events"]:
        if group:
            continue
        if k >= 0:
            saved[k] = (t, anchor)
        if key >= 0:
            archived, a = saved[key]
            keys, w = params[a]
            pred = predict(x, keys, w)
            errs = {d: loss(pred, v) for d, v in means.items()}
            near = min(errs, key=errs.get)
            ok = near == labels[t] and errs[labels[t]] < 0.025
            calls.append(
                [
                    t,
                    key,
                    archived,
                    a,
                    labels[a],
                    labels[t],
                    near,
                    int(ok),
                    *errs.values(),
                ]
            )
    outcomes = []
    for j in range(6, 12):
        t = cuts[j]
        first = next((v for v in calls if t <= v[0] < t + 24), None)
        ok = bool(first and first[2] < t and first[7])
        tag = bool(first and first[4] == orders[j])
        outcomes.append(
            [
                t,
                orders[j],
                first[0] if first else -1,
                ok,
                tag,
                *z["err"][:, t : t + 32].mean(1),
            ]
        )
    return dict(calls=np.array(calls).reshape(-1, 14), outcomes=np.array(outcomes))


def run_c(start, folder, verify):
    with np.load(f"raw/train{start}.npz") as f:
        net = policy(f)
    data = {}
    for i in range(10):
        s = start + 8000 + i
        z = run(s, "open", net, ("learned", "no_archive"), new_agent, order(s))
        z.update(inspect(z, s))
        data.update({f"{i}_{k}": v for k, v in z.items()})
    path = folder / f"confirm{start}.npz"
    if verify:
        with np.load(path, allow_pickle=False) as f:
            assert set(f.files) == set(data)
            for k, v in data.items():
                np.testing.assert_array_equal(f[k], v, strict=True)
    else:
        with path.open("xb") as f:
            np.savez_compressed(f, **data)
    print(path, len(data), flush=True)


def stats(outcomes, calls, s):
    x = outcomes.mean(1)
    idx = rng(s, 182).integers(len(x), size=(5000, len(x)))
    ci = interval(x[:, 6] - x[:, 5], idx)
    correct = int(outcomes[:, :, 3].sum())
    wrong = int((calls[:, 7] == 0).sum())
    means = x[:, 5:].mean(0)
    n = outcomes[:, :, 3].size
    result = dict(
        returns=n,
        functional=correct,
        tag=int(outcomes[:, :, 4].sum()),
        calls=len(calls),
        wrong=wrong,
        mse=means.tolist(),
        gain=ci,
    )
    if s in SEEDS:
        result["support"] = bool(
            correct >= 0.9 * n
            and wrong <= 0.1 * len(calls)
            and means[0] <= 0.85 * means[1]
            and ci[1] > 0
        )
    return result


def report(folder):
    pooled = []
    results = {}
    for seed in SEEDS:
        with np.load(folder / f"confirm{seed}.npz") as z:
            outcomes = np.stack([z[f"{i}_outcomes"] for i in range(10)])
            calls = np.vstack([z[f"{i}_calls"] for i in range(10)])
        results[seed] = stats(outcomes, calls, seed)
        pooled.append((outcomes, calls))
    results["pooled"] = stats(*[np.concatenate(v) for v in zip(*pooled)], 15)
    return json.dumps(results, indent=2, allow_nan=False) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if not args.verify:
        args.folder.mkdir(exist_ok=False)
    with ProcessPoolExecutor(3) as pool:
        jobs = [pool.submit(run_c, s, args.folder, args.verify) for s in SEEDS]
        for j in jobs:
            j.result()
    text = report(args.folder)
    p = args.folder / "summary.json"
    if args.verify:
        assert p.read_text() == text
    else:
        p.write_text(text)
