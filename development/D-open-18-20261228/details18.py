"""Descriptive decomposition. No statistics here affect the agent or tests."""

import csv
import io
import json
from pathlib import Path
import numpy as np
from measure18 import rows
from world18 import SEEDS, KINDS
from trial18 import CHECK, FIELDS
from agent18 import GROUPS
from transfer18 import NAMES


def breakdown(folder):
    z = np.concatenate(
        [row["check"] for seed in SEEDS for row in rows(Path(folder), seed, "mixed")]
    )
    result = {}
    for k, name in enumerate((*KINDS, "all")):
        v = z[(z[:, 10] == 1) & ((z[:, 9] == k) if name != "all" else True)]
        if len(v) == 0:
            continue
        a = {f: v[:, i] for i, f in enumerate(CHECK)}
        paid = a["opened"] > 0
        pos = a["gain"] >= 0.02
        initial = a["initial"] > 0
        use = paid & ~initial
        result[name] = dict(
            n=len(v),
            useful=int(pos.sum()),
            opened=int(paid.sum()),
            hits=int((pos & paid).sum()),
            introduced=int(use.sum()),
            introduced_hits=int((pos & use).sum()),
            initial_hits=int((pos & initial).sum()),
            changed_block=int((paid & (a["wide"] == 5)).sum()),
            replaced=int((paid & (a["wide"] == 6)).sum()),
            hurt=int((paid & (a["gain"] <= -0.02)).sum()),
            no_change=int((paid & (a["short"] == a["wide"])).sum()),
        )
    return result


def detail():
    out = io.StringIO()
    wr = csv.writer(out, lineterminator="\n")
    wr.writerow(["stage", "seed", "policy", *FIELDS])
    stat = {}
    for folder, names, offset in [("raw", GROUPS, 100), ("transfer", NAMES, 500)]:
        stat[folder] = breakdown(folder)
        for seed in SEEDS:
            for i, z in enumerate(rows(Path(folder), seed, "mixed")):
                for name, row in zip(names, z["metrics"]):
                    wr.writerow([folder, seed + offset + i, name, *row])
    return out.getvalue(), json.dumps(stat, indent=2, allow_nan=False) + "\n"


if __name__ == "__main__":
    csv_text, text = detail()
    Path("lives.csv").write_text(csv_text)
    Path("diagnostics.json").write_text(text)
