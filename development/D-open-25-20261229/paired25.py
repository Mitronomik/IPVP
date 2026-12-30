"""Descriptive comparison against the exact mean over uniform feasible actions."""

import csv
import json
import numpy as np
from audit25 import write
from trial25 import JOBS, rng


def diagnostic():
    with open("forks.csv") as f:
        rows = [r for r in csv.DictReader(f) if int(r["step"]) >= 0]
    groups = {}
    for r in rows:
        groups.setdefault((int(r["seed"]), r["case"]), []).append(r)
    records = []
    for (seed, path), group in groups.items():
        assert sorted(int(r["action"]) for r in group) == list(range(5))
        loss = np.array([float(r["mse"]) for r in group])
        pred = np.array([float(r["estimate"]) for r in group])
        selected = pred.argmin()
        assert group[selected]["action"] == group[selected]["long"]
        records.append(
            [
                seed,
                loss.mean(),
                loss[selected],
                loss.min(),
                np.sum(loss == loss.min()) / len(loss),
            ]
        )
    ar = np.array(records)
    by_life = np.stack([ar[ar[:, 0] == s, 1:].mean(0) for s in JOBS])
    gain = by_life[:, 0] - by_life[:, 1]
    ix = rng(25, 257).integers(len(gain), size=(5000, len(gain)))
    return dict(
        decision_weighted=ar[:, 1:].mean(0).tolist(),
        life_weighted=by_life.mean(0).tolist(),
        life_gain=[
            float(gain.mean()),
            *np.quantile(gain[ix].mean(1), [0.025, 0.975]).tolist(),
        ],
    )


if __name__ == "__main__":
    result = diagnostic()
    write("paired.json", json.dumps(result, indent=2) + "\n")
    print(result)
