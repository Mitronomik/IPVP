"""Post hoc decomposition of selection and realized gain by omitted question."""
import csv
from pathlib import Path
import sys
import numpy as np


def describe(root, results):
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["panel", "seed", "line", "missing", "weight", "requested", "valuable", "found",
                  "within", "between", "gain", "always_gain", "diagnostic_gain"])
    with np.load(results / "paired.npz", allow_pickle=False) as archive:
        for panel, start in (("test", 1), ("confirm", 2)):
            with np.load(root / (panel + ".npz"), allow_pickle=False) as data:
                miss, costs = data["missing"], data["fork_J"]
            a = {k.split("_", 1)[1]: archive[k] for k in archive if k.startswith(panel+"_")}
            w = np.zeros((12, 8))
            w[2:8, start:6] = 1/6
            w[2:, 6:] = 1/10
            w /= 8-start
            x, good = a["requested"], a["opportunity"]
            selected = np.take_along_axis(costs, a["restricted"][..., None], axis=-1)[..., 0]
            omitted = np.take_along_axis(costs, miss[..., None], axis=-1)[..., 0]
            for i, ids in enumerate(a["seeds"]):
                total = 0.
                for k in range(3):
                    mask = w*(miss[i] == k)
                    share = mask.sum()
                    take = (mask*x[i]).sum()
                    valuable = (mask*good[i]).sum()
                    found = (mask*x[i]*good[i]).sum()
                    expected = take*valuable/share if share else 0.
                    within = found-expected
                    between = expected-share*a["rate"][i]*a["available"][i]
                    total += within+between
                    gain = (mask*a["delta"][i]).sum()
                    fixed = (mask*(selected[i]-omitted[i])).sum()
                    diagnosis = (mask*a["diagnostic_gain"][i]).sum()
                    out.writerow([panel, *ids, k, share, take, valuable, found, within, between, gain, fixed, diagnosis])
                np.testing.assert_allclose(total, a["selective"][i], atol=1e-14, rtol=0.)


if __name__ == "__main__":
    if len(sys.argv) != 3 or not __debug__:
        raise SystemExit("python3 -B decompose26.py LIFE_RESULTS RESULTS > decomposition.csv")
    describe(*map(Path, sys.argv[1:]))
