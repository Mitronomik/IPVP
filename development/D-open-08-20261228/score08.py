"""Prespecified paired estimates, with external model identification only at scoring."""

from pathlib import Path
import csv
import json
import numpy as np
from world08 import FITS, BRANCH, TIMES, S, rng, assignment
from trial08 import METHODS


def acc(p, truth):
    return (1 + p * truth) / 2


def slot(a, ids):
    return np.take_along_axis(a, ids[:, None, None], axis=-1)[..., 0]


def group(a, mask):
    return (a * mask).sum(1) / mask.sum(1)


def measure(z, key):
    past, valid, pred, probes, mass, inverted = [
        z[key + "_" + field]
        for field in ("past", "valid", "pred", "probes", "mass", "inverted")
    ]
    ids, good = assignment(past, valid, z["laws"])
    a, b = z["laws"][:, :2].transpose(1, 0, 2)
    same = z["rules"][:, 0] == a
    held = (np.arange(16) == z["held"][:, :, None]).any(1)
    rows = {}
    for i, name in enumerate(METHODS):
        row = {}
        for j, branch in enumerate(BRANCH):
            step = acc(pred[j, i], z["truth"][:, j])
            row[branch + "_full"] = step.mean(1)
            row[branch + "_early"] = step[:, S : S + 32].mean(1)
            for k, t in enumerate(TIMES):
                rule = a if j == 0 and t > 128 else z["rules"][:, j]
                correct = acc(probes[j, i, :, k], rule)
                row[f"{branch}_{t}"] = correct.mean(1)
                if j == 0:
                    row[f"old_{t}"] = group(correct, same)
                    row[f"changed_{t}"] = group(correct, ~same)
                if t == 32 and j >= 4:
                    row[branch + "_hidden"] = group(correct, held)
        row["mix"] = (row["material_hidden"] + row["shape_hidden"]) / 2
        rows[name] = row
    pupil = rows["reader"]
    for k, target in enumerate((a, b)):
        label = "AB"[k]
        pupil[label + "_ready"] = good[:, k].astype(float)
        for j in (0, 1, 2):
            weight = slot(mass[j], ids[:, k]) * good[:, k, None]
            pupil[label + "_" + BRANCH[j] + "_weight"] = weight.mean(1)
            pupil[label + "_" + BRANCH[j] + "_unchanged_weight"] = group(weight, same)
        effect = []
        for j in (4, 5):
            rule = z["rules"][:, j]
            baseline = probes[j, 0, :, TIMES.index(32)]
            counter = np.where(good[:, k, None], slot(inverted[j], ids[:, k]), baseline)
            damage = acc(baseline, rule) - acc(counter, rule)
            own = group(damage, held & (rule == target))
            other = group(damage, held & (rule != target))
            effect.append([own, other])
        pupil[label + "_own"], pupil[label + "_other"] = np.mean(effect, axis=0)
    return rows


def analyze(rows, seed):
    r = rows["reader"]
    n = len(r["mix"])
    index = rng(seed, 83).integers(n, size=(5000, n))

    def diff(a, b):
        d = a - b
        return [
            float(d.mean()),
            *np.quantile(d[index].mean(1), [0.025, 0.975]).tolist(),
        ]

    effects = dict(
        recognition=diff(r["A_partial_weight"], r["A_novel_weight"]),
        unchanged_mass=diff(
            r["A_partial_unchanged_weight"], r["A_novel_unchanged_weight"]
        ),
        revision=diff(r["changed_128"], r["changed_16"]),
        selective_A=diff(r["A_own"], r["A_other"]),
        selective_B=diff(r["B_own"], r["B_other"]),
    )
    for label in METHODS[1:]:
        for field in (
            "old_32",
            "changed_128",
            "old_128",
            "partial_192",
            "exact_128",
            "mix",
            "partial_full",
            "material_full",
            "shape_full",
            "same_full",
            "novel_full",
        ):
            effects[label + "_" + field] = diff(r[field], rows[label][field])

    def gain(name, threshold):
        v, low, _ = effects[name]
        return v >= threshold and low > 0

    passed = dict(
        identify=r["old_32"].mean() >= 0.85 and gain("recognition", 0.1),
        correct=r["changed_128"].mean() >= 0.85 and gain("revision", 0.15),
        preserve=r["old_128"].mean() >= 0.95,
        return_original=r["partial_192"].mean() >= 0.90,
        exact=effects["open07_exact_128"][0] >= -0.02,
        combine=r["mix"].mean() >= 0.75
        and gain("open07_mix", 0.1)
        and gain("blocked_mix", 0.1),
        source_A=gain("selective_A", 0.15),
        source_B=gain("selective_B", 0.15),
        blind=0.43 <= r["blind_hidden"].mean() <= 0.57,
    )
    return dict(
        criteria={k: bool(v) for k, v in passed.items()},
        all_pass=all(passed.values()),
        contrasts=effects,
        means={
            j: {k: float(v.mean()) for k, v in item.items()} for j, item in rows.items()
        },
    )


def write(root):
    root.mkdir(exist_ok=True)
    stats = {}
    summary = {}
    for seed in FITS:
        with np.load(f"raw/{seed}.npz") as f:
            z = dict(f)
        for key in ("main", "stress"):
            label = f"{seed}_{key}"
            rows = measure(z, key)
            summary[label] = analyze(rows, seed)
            for policy, vals in rows.items():
                for field, v in vals.items():
                    stats[f"{label}.{policy}.{field}"] = v
    np.savez_compressed(root / "worlds.npz", **stats)
    (root / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    with (root / "contrasts.csv").open("w") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["series", "effect", "difference", "low", "high"])
        for label, record in summary.items():
            for field, values in record["contrasts"].items():
                out.writerow([label, field, *values])


if __name__ == "__main__":
    write(Path("derived"))
