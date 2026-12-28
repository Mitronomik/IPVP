"""Audit complete archives without tuning or replacing the original results."""

from pathlib import Path
import sys
import numpy as np
from agent15 import PREV, RATE, SPACE
from demo15 import SNAP, replay
from diagnostic15 import evaluate
from measure15 import report
from follow15 import report as report_b
from confirm15 import report as report_c, inspect
from chart15 import chart
from world15 import SEEDS, MODES

sys.path.append(str(PREV.parents[1] / "tools"))
from verify import verify  # noqa: E402


def check():
    count = 0
    for folder, modes in (("raw", MODES), ("recent", MODES), ("confirm", ["confirm"])):
        for mode in modes:
            for seed in SEEDS:
                with np.load(f"{folder}/{mode}{seed}.npz", allow_pickle=False) as f:
                    count += len(f.files)
                    for i in range(10):
                        z = {
                            k.split("_", 1)[1]: f[k]
                            for k in f.files
                            if k.startswith(f"{i}_")
                        }
                        n = z["cuts"][-1]
                        assert (
                            z["err"].shape == z["width"].shape
                            and z["err"].shape[1] == n
                        )
                        assert np.isfinite(z["err"]).all()
                        assert (z["end"][:, 0] <= n * RATE).all()
                        assert (z["end"][:, 2] <= SPACE).all()
                        if folder == "confirm":
                            for k, v in inspect(z, seed + 8000 + i).items():
                                np.testing.assert_array_equal(v, z[k])
        print(folder, "within run budgets")
    print(count, "trial arrays + 33 training arrays")
    assert report() == (
        Path("summary.json").read_text(),
        Path("lives.json").read_text(),
    )
    assert report_b(Path("recent")) == Path("recent/summary.json").read_text()
    assert report_c(Path("confirm")) == Path("confirm/summary.json").read_text()
    assert evaluate() == Path("retrieval.csv").read_text()
    assert chart() == Path("life.svg").read_text()
    assert replay(True) == SNAP.read_text()
    replay()


if __name__ == "__main__":
    for directory in (PREV, Path(__file__).resolve().parent):
        print(directory.name, verify(directory / "SHA256SUMS"), "verified")
    check()
