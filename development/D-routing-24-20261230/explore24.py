"""Post hoc counts, reported separately. These do not modify any decision rule."""
import csv
import json
from pathlib import Path
import sys
import numpy as np


def describe(path):
    modes = json.loads((path / "summary.json").read_text())["modes"]
    rows = csv.writer(sys.stdout, lineterminator="\n")
    rows.writerow(["panel", "mode", "initial", "paths", "new", "old", "new_then_old",
                   "old_without_new_majority", "old_without_ever_buying_new",
                   "stable_new_old", "both_orientations_stable_new_old"])
    with np.load(path / "paired.npz", allow_pickle=False) as archive:
        for panel in ("test", "confirm"):
            h = archive[panel+"_right"]
            spent = archive[panel+"_spent"]
            for j, key in enumerate(modes):
                if key in ("free", "hold"):
                    continue
                assert (spent[:, :4, 4:, j] == 3).all()
                stable = h[:, :2, 4, j] >= 2
                new = h[:, 2:4, 4, j] >= 2
                old = h[:, 2:4, 5, j] >= 2
                never = h[:, 2:4, 2, j] == 0
                assert not (never & new).any()
                triple = stable & new & old
                for role, col in (("A", 0), ("B", 1), ("pooled", slice(None))):
                    obs = [int(x[:, col].sum()) for x in
                           (new, old, new & old, ~new & old, never & old, triple)]
                    assert obs[1] == obs[2]+obs[3] and obs[4] <= obs[3]
                    rows.writerow([panel, key, role, new[:, col].size, *obs,
                                   int(triple.all(axis=1).sum()) if role == "pooled" else ""])


if __name__ == "__main__":
    if len(sys.argv) != 2 or not __debug__:
        raise SystemExit("python3 -B explore24.py RESULTS > paths.csv")
    describe(Path(sys.argv[1]))
