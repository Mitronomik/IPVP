"""Exploratory paired substitutions after observing D. No refit or new conditions."""

from pathlib import Path
import json
import numpy as np
from choice19 import TRAIN, COUNT, SEEDS, rng
from measure19 import ci


def effects(s):
    with np.load(f"choice/choice{s}.npz") as f:
        actions = f["action"][:, TRAIN:, 0]
        fees = f["fee"][:, TRAIN:]
        losses = f["test"][:, TRAIN:] + fees[:, :, None] * COUNT
    out = []
    for a, p, z in zip(actions, fees, losses):
        actual = z[np.arange(len(a)), a]
        values = [z[np.arange(len(a)), (a != 0).astype(int)]]
        for mode in ("any", "source", "depth"):
            alt = actual.copy()
            for t, act in enumerate(a):
                if act == 0:
                    continue
                allowed = (a > 0) & (p == p[t])
                if mode == "source":
                    allowed &= COUNT[a] == COUNT[act]
                if mode == "depth":
                    allowed &= (a - 1) // 2 == (act - 1) // 2
                alt[t] = z[t, a[allowed]].mean()
            values.append(alt)
        out.append(np.mean(np.array(values) - actual, axis=1))
    return np.array(out)


def report():
    data = {s: effects(s) for s in SEEDS}
    data[19] = np.concatenate(list(data.values()))
    out = {}
    for s, x in data.items():
        idx = rng(s, 436).integers(len(x), size=(5000, len(x)))
        out[s if s != 19 else "pooled"] = {
            k: ci(v, idx)
            for k, v in zip(
                (
                    "always_recall3_if_search",
                    "shuffle_search",
                    "shuffle_source",
                    "shuffle_depth",
                ),
                x.T,
            )
        }
    return json.dumps(out, indent=2, allow_nan=False) + "\n"


if __name__ == "__main__":
    with Path("choice/exploratory.json").open("x") as f:
        f.write(report())
