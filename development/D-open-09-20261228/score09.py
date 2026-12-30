"""Prespecified paired analysis. The clean law enters here for evaluation only."""

from pathlib import Path
import json
import csv
import numpy as np
from scope09 import FITS, BRANCH, TIMES, truth_at, rng, observed_delta
from gate09 import METHODS


def avg(a, mask):
    return (a * mask).sum(-1) / mask.sum(-1)


def rank_auc(delta, score, held):
    pairs = ((delta > 0) & held)[:, :, None] & ((delta < 0) & held)[:, None, :]
    diff = score[:, :, None] - score[:, None, :]
    wins = (pairs * ((diff > 0) + 0.5 * (diff == 0))).sum((1, 2))
    n = pairs.sum((1, 2))
    return np.divide(wins, n, out=np.full(len(n), np.nan), where=n > 0)


def measure(z, key):
    val = {k[len(key) + 1 :]: v for k, v in z.items() if k.startswith(key + "_")}
    rows = {}
    h = z["held"]
    changed = z["change"]
    for j, name in enumerate(BRANCH):
        m = np.unpackbits(val["keepout"][j], axis=-1).astype(bool)
        for it, t in enumerate(TIMES):
            old = val["old"][it]
            recent = val["recent"][j, it] / 100
            y = truth_at(z, np.full(len(h), j), t)
            selected, flat, global_, rule = np.where(m[it], recent, old)
            pred = np.stack(
                [
                    selected,
                    old,
                    recent,
                    flat,
                    global_,
                    rule,
                    val["current"][j, it].astype(float),
                ]
            )
            err = ((pred - y) * 0.5) ** 2
            prefix = f"{name}.{t}."
            rows[prefix + "omit"] = avg(m[it, 0], h)
            if name in ("domain", "return", "glitch"):
                rows[prefix + "affected"] = avg(m[it, 0], h & changed)
                rows[prefix + "preserved"] = avg(m[it, 0], h & ~changed)
            if t == 24 or (t == 48 and name in ("domain", "return")):
                for p, method in enumerate(METHODS):
                    rows[prefix + method] = avg(err[p], h)
                    rows[prefix + method + "_visible"] = avg(err[p], ~h)
                    rows[prefix + method + "_accuracy"] = avg(
                        (1 + np.sign(pred[p]) * y) / 2, h
                    )
                if name == "return":
                    rows[prefix + "affected_cost"] = avg(err[0] - err[1], h & changed)
            if t == 24:
                if name == "domain":
                    d = observed_delta(old, recent, y)
                    rows["auc"] = rank_auc(d, val["advantage"][j], h)
                mask = z[name] if name in ("blind", "xor") else changed
                if name in ("blind", "xor", "domain"):
                    rows[name + ".boundary"] = avg(m[it, 0] == mask, h)
        for a, stage in enumerate(("before", "after", "cycle")):
            for p, method in enumerate(METHODS):
                rows[f"{name}.{stage}.{method}"] = val["phase_loss"][j, a, p]
    return rows


def analyze(rows, seed):
    n = len(rows["auc"])
    index = rng(seed, 93).integers(n, size=(5000, n))

    def ci(x):
        if not np.isfinite(x).any():
            return [None, None, None]
        return [
            float(np.nanmean(x)),
            *np.nanquantile(np.nanmean(x[index], axis=1), [0.025, 0.975]).tolist(),
        ]

    def loss(name, policy):
        return rows[f"{name}.24.{policy}"]

    tests = dict(
        auc=ci(rows["auc"]),
        reverse=ci(rows["domain.48.affected"] - rows["return.48.affected"]),
        return_cost=ci(rows["return.48.affected_cost"]),
    )
    for label in BRANCH:
        for method in METHODS[1:]:
            tests[label + "_" + method] = ci(
                loss(label, method) - loss(label, "select")
            )
            tests[label + "_after_" + method] = ci(
                rows[label + ".after." + method] - rows[label + ".after.select"]
            )
    means = {
        k: (float(np.nanmean(v)) if np.isfinite(v).any() else None)
        for k, v in rows.items()
    }
    means["coverage"] = float(np.isfinite(rows["auc"]).mean())

    def gain(field, threshold):
        v, low, _ = tests[field]
        return v is not None and v >= threshold and low > 0

    passed = dict(
        anticipate=means["coverage"] >= 0.95
        and tests["auc"][0] >= 0.80
        and tests["auc"][1] > 0.5,
        restrict=gain("domain_old", 0.05)
        and gain("domain_recent", 0.05)
        and tests["stable_old"][0] >= -0.02,
        scope=means["domain.24.affected"] >= 0.75
        and means["domain.24.preserved"] <= 0.20
        and gain("domain_ungrouped", 0.05)
        and 0.43 <= means["blind.boundary"] <= 0.57,
        restore=gain("reverse", 0.50)
        and tests["return_cost"][0] <= 0.03
        and tests["glitch_old"][0] >= -0.03,
    )
    return dict(
        criteria={k: bool(v) for k, v in passed.items()},
        all_pass=all(passed.values()),
        contrasts=tests,
        means=means,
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
            for field, v in rows.items():
                stats[f"{label}.{field}"] = v
    np.savez_compressed(root / "worlds.npz", **stats)
    (root / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    with (root / "contrasts.csv").open("w") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["series", "effect", "difference_or_auc", "low", "high"])
        for label, record in summary.items():
            for field, values in record["contrasts"].items():
                out.writerow([label, field, *values])


if __name__ == "__main__":
    write(Path("derived"))
