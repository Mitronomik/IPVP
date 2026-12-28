"""Replay both trainings, all actions and the analysis. Run in this directory."""

from pathlib import Path
import tempfile
import json
import sys
import csv
import numpy as np
from diagnostics import tables, whole
from measure import build
from panels import SEEDS
from study import run

sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from verify import verify


def compare(file, expected):
    with np.load(file, allow_pickle=False) as archive:
        assert set(archive.files) == set(expected)
        for k, v in expected.items():
            np.testing.assert_array_equal(archive[k], v, strict=True, err_msg=k)
    print(file, len(expected), "arrays exact")


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    assert Path.cwd() == root
    print("verified", verify(root / "SHA256SUMS"), "entries")
    for seed in SEEDS:
        compare(root / "raw" / f"{seed}.npz", run(seed))
    report, stats = build(root)
    assert report == json.loads(Path("results.json").read_text())
    compare(root / "derived/by_world.npz", stats)
    with open("contrasts.csv") as f:
        rows = list(csv.reader(f))[1:]
        assert rows == [
            [s, k, *map(str, v)]
            for s, d in report.items()
            for k, v in d["contrasts"].items()
        ]
    with tempfile.TemporaryDirectory() as td:
        tables(Path(td))
        whole(Path(td))
        for filename in ("specificity.csv", "profile.csv", "whole.csv"):
            assert Path(filename).read_bytes() == (Path(td) / filename).read_bytes()
    print("JSON and four CSVs reproduced")
