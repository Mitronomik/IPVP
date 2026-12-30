"""Validate the stage, paired outcomes, weight restoration and descriptive tables."""

from pathlib import Path
import sys
import json
import numpy as np
from agent13 import PREV
from demo13 import replay, checkpoint, SNAP
from measure13 import report
from lab13 import SEEDS
from depth13 import stats

sys.path.append(str(PREV.parents[1] / "tools"))
from verify import verify  # noqa: E402


def check():
    for root in (PREV, Path(__file__).resolve().parent):
        print(root.name, verify(root / "SHA256SUMS"), "verified")
    assert report() == Path("summary.json").read_text()
    assert checkpoint() == SNAP.read_text()
    replay()
    summary = json.loads(Path("depth/summary.json").read_text())
    all_err = []
    for seed in SEEDS:
        with np.load(f"depth/depth{seed}.npz") as f:
            err = f["mse"]
            all_err.append(err)
            assert stats(err, seed) == summary[str(seed)]
        with np.load(f"raw/trial{seed}.npz") as f:
            np.testing.assert_array_equal(f["kind"], f["kind"][f["perm"]])
            np.testing.assert_array_equal(f["gap"] > 0, f["gap"][f["perm"]] > 0)
            for i, j in ((0, 1), (2, 3)):
                np.testing.assert_array_equal(f["err"][:, i], f["err"][:, j])
                np.testing.assert_array_equal(f["f"][:, i, :13], f["f"][:, j, :13])
    assert stats(np.concatenate(all_err), 13) == summary["pooled"]


if __name__ == "__main__":
    check()
