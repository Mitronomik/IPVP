"""Confirmatory scoring. Latent laws enter only here and in the simulator."""

from itertools import permutations
from pathlib import Path
import csv
import json
import numpy as np
from streams import SEEDS, POLICIES, BRANCHES, rng, exam, stack


def assignment(snapshot, valid, laws):
    # Exhaustive matching, independent of all post-fork choices.
    ids = np.array(list(permutations(range(4), 3)))
    quality = (1 + np.einsum("nik,njk->nij", np.sign(snapshot), laws[:, :3]) / 16) / 2
    q = quality[:, ids, np.arange(3)]
    total = np.where(valid[:, ids].all(-1), q.sum(-1), -1)
    win = total.argmax(1)
    good = (q[np.arange(len(win)), win] >= 13 / 16) & (total.max(1) >= 0)[:, None]
    return ids[win], good


def after(x, cut, length=96):
    return x[np.arange(len(x))[:, None], cut[:, None] + np.arange(length)]


def full(x, cut):
    mask = np.arange(x.shape[-1]) < cut[:, None] + 96
    return (x * mask).sum(1) / mask.sum(1)


def first(matches):
    return np.where(matches.any(1), matches.argmax(1), 96)


def same(actions, slot):
    # Once the old instance is replaced, its ID cannot be revived by reusing the slot.
    selected = actions % 4 == slot[:, None]
    replaced = np.maximum.accumulate((actions >= 4) & selected, axis=1)
    return selected & ~replaced


def measure(z, key):
    _, truth, _, ends, laws = stack(exam(int(i), key == "shift") for i in z["seeds"])
    cut = ends[:, -1]
    result = {}
    for i, policy in enumerate(POLICIES):
        a, p, s, v = [
            z[key + "_" + field][i]
            for field in ("actions", "pred", "snapshot", "valid")
        ]
        ids, good = assignment(s, v, laws)
        correct = (1 + np.sign(p) * truth) / 2
        row = dict(retained=good.all(1), occupancy=v.sum(1))
        for j, name in enumerate(BRANCHES[: a.shape[1]]):
            acc = correct[:, j]
            now = after(acc, cut)
            post = after(a[:, j], cut)
            prev = after(a[:, j], cut - 1)
            row[name + "_early"] = now[:, :24].mean(1)
            row[name + "_late"] = now[:, -24:].mean(1)
            row[name + "_full"] = full(acc, cut)
            row[name + "_creates"] = (post >= 4).sum(1)
            row[name + "_switch"] = ((post >= 4) | (post % 4 != prev % 4)).mean(1)
            for k in range(0, 96, 8):
                row[f"{name}_bin{k}"] = now[:, k : k + 8].mean(1)
        for j, name in enumerate("ABC"):
            start = ends[:, j - 1] if j else np.zeros_like(cut)
            row[name + "_first"] = after(correct[:, 0], start, 24).mean(1)
            row[name + "_stored"] = good[:, j]
            match = same(after(a[:, [0, 1, 3][j]], cut), ids[:, j]) & good[:, j, None]
            false = same(after(a[:, 2], cut), ids[:, j]) & good[:, j, None]
            row[name + "_recognize"] = match[:, 8:24].mean(1)
            row[name + "_false"] = false[:, 8:24].mean(1)
            row[name + "_delay"] = first(match)
        for field in ("early", "late", "full", "recognize", "false", "delay", "first"):
            row[field] = (row["A_" + field] + row["B_" + field]) / 2
        result[policy] = row
    return result


def analyze(rows, seed):
    n = len(rows["bank"]["early"])
    index = rng(seed, 78).integers(n, size=(5000, n))

    def diff(x, y):
        d = x - y
        return [
            float(d.mean()),
            *np.quantile(d[index].mean(1), [0.025, 0.975]).tolist(),
        ]

    bank = rows["bank"]
    contrasts = dict(
        selective=diff(bank["recognize"], bank["false"]),
        novel=diff(bank["early"], bank["D_early"]),
    )
    for label in POLICIES[1:]:
        for field in ("early", "full", "D_early", "stable_full", "C_early"):
            if field in bank:
                contrasts[label + "_" + field] = diff(bank[field], rows[label][field])

    def gain(name, threshold):
        mean, low, _ = contrasts[name]
        return mean >= threshold and low > 0

    passed = dict(
        storage=bank["retained"].mean() >= 0.60,
        recognition=bank["recognize"].mean() >= 0.60 and gain("selective", 0.30),
        novel=gain("novel", 0.08),
        deletion=gain("erase_early", 0.08),
        single=gain("one_early", 0.05),
        cycle=gain("one_full", 0),
    )
    if "stable_full" in bank:
        passed["stable"] = contrasts["one_stable_full"][0] >= -0.01
    means = {
        name: {k: float(v.mean()) for k, v in row.items()} for name, row in rows.items()
    }
    return dict(
        criteria={k: bool(v) for k, v in passed.items()},
        all_pass=all(passed.values()),
        contrasts=contrasts,
        means=means,
    )


def build():
    report = {}
    stats = {}
    for seed in SEEDS:
        with np.load(f"raw/{seed}.npz") as f:
            z = dict(f)
        for key in ("main", "shift"):
            rows = measure(z, key)
            label = f"{seed}_{key}"
            report[label] = analyze(rows, seed)
            for name, row in rows.items():
                for metric, v in row.items():
                    stats[f"{label}.{name}.{metric}"] = v
    return report, stats


def write(root):
    root.mkdir(exist_ok=True)
    report, stats = build()
    np.savez_compressed(root / "worlds.npz", **stats)
    (root / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    with (root / "comparisons.csv").open("w") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["series", "comparison", "mean", "low", "high"])
        for label, record in report.items():
            for k, v in record["contrasts"].items():
                out.writerow([label, k, *v])


if __name__ == "__main__":
    write(Path("derived"))
