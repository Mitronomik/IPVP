"""Reproduce the full numerical experiment in memory, without changing its archives."""

import tempfile
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
import numpy as np
from trial import run
from streams import SEEDS
import metrics
import traceback07
from plot07 import svg

sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from verify import verify


def compare(file, expected):
    with np.load(file, allow_pickle=False) as archive:
        assert set(archive.files) == set(expected)
        for k, v in expected.items():
            np.testing.assert_array_equal(archive[k], v, strict=True, err_msg=k)
    print(file, len(expected), "arrays exact", flush=True)


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    assert Path.cwd() == root
    print("verified", verify(root / "SHA256SUMS"), "entries")
    for seed in SEEDS:
        compare(f"raw/{seed}.npz", run(seed))
    with tempfile.TemporaryDirectory() as td:
        metrics.write(Path(td))
        traceback07.write(Path(td))
        with np.load(Path(td) / "worlds.npz") as f:
            compare("derived/worlds.npz", dict(f))
        for filename in ("summary.json", "comparisons.csv", "continuity.csv"):
            assert (Path(td) / filename).read_bytes() == (
                Path("derived") / filename
            ).read_bytes()
    assert svg() == Path("derived/recall.svg").read_text()
    ET.fromstring(svg())
    print("Summary, both CSVs and chart reproduced")
