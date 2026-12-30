"""Exploratory breakdown after preregistered scoring. No tuning or new training."""

import csv
import json
import numpy as np
from agent27 import JOBS, METHODS, FAMILIES, THRESHOLD
from audit26 import write


def rows(name):
    with open(name + ".csv") as f:
        return list(csv.DictReader(f))


def total(items, k):
    return sum(int(r[k]) for r in items)


def diagnostics():
    arms = rows("arms")
    loops = rows("loops")
    lives = rows("lives")
    out = {
        k: total(lives, k)
        for k in (
            "train_queries",
            "test_queries",
            "auto_per_policy",
            "train_pairs",
            "test_pairs",
        )
    }
    out["shared_descriptors"] = [int(v["overlap"]) for v in lives]
    x = np.array([float(v["primary"]) for v in arms]).reshape(-1, len(METHODS))
    diff = x - x[:, [0]]
    out["better_than_progress"] = (diff < 0).sum(0).tolist()
    out["equal_progress"] = (diff == 0).sum(0).tolist()
    bad = x[:, 3] >= 0.08
    out["v17_failure_share_of_total_gain"] = float(
        diff[bad, 3].sum() / diff[:, 3].sum()
    )
    out["without_v17_failures"] = x[~bad].mean(0).tolist()
    for name in METHODS:
        records = [r for r in arms if r["policy"] == name]
        out[name] = dict(
            cap_paths=total(records, "cap_paths"), maps=total(records, "total_maps")
        )
        for family in FAMILIES:
            sub = [r for r in loops if r["policy"] == name and r["family"] == family]
            out[name][family] = {
                k: total(sub, k) for k in ("runs", "events", "reviews", "changed")
            }
            out[name][family]["longest"] = max(int(r["longest"]) for r in sub)
    for part in ("train", "test"):
        data = []
        for seed in JOBS:
            with np.load(f"raw/life{seed}.npz") as z:
                data.append(z[part + "results"])
        data = np.vstack(data)
        noisy, clean = (data[:, :, 0] - data[:, :, 1]).transpose(2, 0, 1)
        harm = clean >= THRESHOLD
        help_ = clean <= -THRESHOLD
        out[part] = dict(
            available=np.isfinite(clean).sum(0).tolist(),
            harm=harm.sum(0).tolist(),
            help=help_.sum(0).tolist(),
            hurt_switched=((noisy >= THRESHOLD) & harm).sum(0).tolist(),
            help_kept=((noisy < THRESHOLD) & help_).sum(0).tolist(),
        )
    return out


if __name__ == "__main__":
    write("diagnostics.json", json.dumps(diagnostics(), indent=2) + "\n")
