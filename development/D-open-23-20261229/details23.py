"""Descriptive post hoc breakdown. Does not select or tune a model."""

import csv
import json
import numpy as np


def details():
    with open("lives.csv") as f:
        rows = list(csv.DictReader(f))
    out = {}
    for draft in (0, 1):
        group = [r for r in rows if int(r["draft_at_C"]) == draft]

        def values(key):
            return np.array([float(r[key]) for r in group])

        info = {"n": len(group)}
        for k in ("B_hits", "after_C_hits", "MSE_C", "MSE_ban", "MSE_continuous"):
            info[k] = float(values(k).mean())
        for k in ("new_on_C", "strict_C", "same_as_ban", "new_on_D", "strict_D"):
            info[k] = int(values(k).sum())
        if draft:
            info["collision"] = int(sum(values("unique_addresses") < 6))
            info["five_correct"] = int(sum(values("draft_B_links") == 5))
            info["moved_four_or_more"] = int(sum(values("draft_moved") >= 4))
        for key in ("B_hits", "after_C_hits"):
            info["strict_" + key] = int(sum(values(key) >= 12))
        born_again = []
        duplicate = []
        for r in group:
            with np.load(f'raw/life{r["seed"]}.npz') as f:
                _, start, end, back, _ = f["cuts"]
                birth = f["born0_0"]
                seal = f["sealed0_0"]
                m = f["maps0_0"].argmax(2)
                first = (
                    (birth >= start) & (birth < end) & (seal > birth) & (seal <= end)
                )
                last = birth >= back
                born_again.append(bool(last.any()))
                duplicate.append(
                    any(
                        np.array_equal(a, b)
                        for a in m[first]
                        for b in m[last & (seal > birth)]
                    )
                )
        info["restart_on_B"] = sum(born_again)
        info["exact_duplicate_sealed"] = sum(duplicate)
        out["unfinished" if draft else "sealed"] = info
    return json.dumps(out, indent=2) + "\n"


if __name__ == "__main__":
    print(details(), end="")
