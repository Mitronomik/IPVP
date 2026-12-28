"""Cross-check all three stages and reproduce exploratory tables separately."""

from pathlib import Path
import numpy as np
from audit17 import PREV, verify, audit, inspect
from world17 import SEEDS, Stream
from strong17 import report as report_b
from repair17 import report as report_c
from chart17 import chart
from diagnostics17 import details
from local17 import detail


def check():
    for directory in (PREV, Path(__file__).resolve().parent):
        print(directory.name, verify(directory / "SHA256SUMS"), "verified")
    audit()
    for folder, offset, report in (
        ("strong", 500, report_b),
        ("repair", 900, report_c),
    ):
        assert report() == Path(folder, "summary.json").read_text()
        count = 0
        for seed in SEEDS:
            with np.load(f"{folder}/mixed{seed}.npz", allow_pickle=False) as f:
                count += len(f.files)
                for i in range(12):
                    z = {
                        k.split("_", 1)[1]: f[k]
                        for k in f.files
                        if k.startswith(f"{i}_")
                    }
                    inspect(z, Stream(seed + offset + i, "mixed"))
        print(folder, count, "arrays")
    assert chart() == Path("effects.svg").read_text()
    assert details() == (
        Path("decisions.csv").read_text(),
        Path("diagnostics.json").read_text(),
    )
    assert detail() == Path("local.csv").read_text()
    print("diagnostics and exploratory replay verified")


if __name__ == "__main__":
    check()
