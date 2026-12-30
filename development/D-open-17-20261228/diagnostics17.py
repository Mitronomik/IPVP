"""Descriptive only. Availability, choices and future six-command loss at the same decisions."""

import csv
import io
import json
from pathlib import Path
import numpy as np
from agent17 import ACTIONS
from world17 import KINDS, SEEDS


def details():
    stream = io.StringIO()
    wr = csv.writer(stream, lineterminator="\n")
    wr.writerow(
        [
            "stage",
            "seed",
            "section",
            "law",
            "step",
            "chosen",
            "prior",
            "chosen_error",
            "prior_error",
            *["loss_" + k for k in ACTIONS],
        ]
    )
    stats = {}
    for folder, offset in (("raw", 100), ("strong", 500)):
        rows = {k: [] for k in KINDS[1:]}
        for seed in SEEDS:
            with np.load(f"{folder}/mixed{seed}.npz") as f:
                for i in range(12):
                    cuts = f[f"{i}_cuts"]
                    kinds = f[f"{i}_kinds"]
                    for a in f[f"{i}_feedback"]:
                        t, k, b = map(int, a[:3])
                        segment = int(np.searchsorted(cuts, t - 1, side="right") - 1)
                        if segment < 14:
                            continue
                        kind = KINDS[kinds[segment]]
                        wr.writerow(
                            [
                                folder,
                                seed + i + offset,
                                segment + 1,
                                kind,
                                t,
                                ACTIONS[k],
                                ACTIONS[b],
                                a[3 + k],
                                a[3 + b],
                                *a[3:],
                            ]
                        )
                        rows[kind].append(a)
        stats[folder] = {}
        for kind, values in rows.items():
            z = np.stack(values)
            v = z[:, 3:]
            selected = z[:, 1].astype(int)
            initial = z[:, 2].astype(int)
            best = np.min(np.where(v >= 0, v, np.inf), axis=1)
            key = np.arange(len(v))
            stats[folder][kind] = dict(
                n=len(v),
                changed=int((selected != initial).sum()),
                old_mse=float(v[key, initial].mean()),
                mse=float(v[key, selected].mean()),
                choices={
                    name: dict(
                        available=int((v[:, i] >= 0).sum()),
                        picked=int((selected == i).sum()),
                        best_including_ties=int((v[:, i] == best).sum()),
                    )
                    for i, name in enumerate(ACTIONS)
                },
            )
    return stream.getvalue(), json.dumps(stats, indent=2, allow_nan=False) + "\n"


if __name__ == "__main__":
    csv_text, data = details()
    Path("decisions.csv").write_text(csv_text)
    Path("diagnostics.json").write_text(data)
