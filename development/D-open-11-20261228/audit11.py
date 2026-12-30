"""Verify stage manifests and regenerate the descriptive analysis."""

import sys
from pathlib import Path
import numpy as np
from agent11 import OLD
from demo11 import replay, checkpoint, SNAPSHOT
from measure11 import report
from paired11 import summary, SEEDS

sys.path.append(str(OLD.parents[1] / "tools"))
from verify import verify  # noqa: E402


def check():
    for folder in (OLD, Path.cwd()):
        print(folder.name, verify(folder / "SHA256SUMS"), "verified")
    assert report() == Path("summary.json").read_text()
    assert summary(Path("paired")) == Path("paired/summary.json").read_text()
    assert checkpoint() == SNAPSHOT.read_text()
    replay()
    logs = []
    for seed in SEEDS:
        with np.load(f"paired/paired{seed}.npz") as f:
            logs.append(f["log"][:, 5, 1])
    log = np.concatenate(logs)
    seq = (log[:, :, 0] == [2, 1, 3]).all(1)
    final = log[seq, 2]
    print(
        "fit then ask then grow",
        len(final),
        "useful growth",
        int((final[:, 6] <= 0.98 * final[:, 5]).sum()),
    )
    print("mean MSE fit/grow", final[:, 5:7].mean(0))


if __name__ == "__main__":
    check()
