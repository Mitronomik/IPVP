"""Bit-exact replay of controller training, tests and analyses without overwriting outputs."""

import sys
import tempfile
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from trial08 import run
from world08 import FITS
import chart08
import extra08
import score08

sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from verify import verify


def compare(path, actual):
    with np.load(path, allow_pickle=False) as archive:
        assert set(archive.files) == set(actual)
        for k, v in actual.items():
            np.testing.assert_array_equal(archive[k], v, strict=True, err_msg=k)
    print(path, len(actual), "arrays reproduced", flush=True)


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    assert Path.cwd() == root
    print("verified", verify(root / "SHA256SUMS"), "entries")
    for seed in FITS:
        compare(f"raw/{seed}.npz", run(seed))
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        score08.write(folder)
        extra08.write(folder)
        with np.load(folder / "worlds.npz") as f:
            compare("derived/worlds.npz", dict(f))
        for name in (
            "summary.json",
            "contrasts.csv",
            "exploratory.csv",
            "early_cost.csv",
        ):
            assert (folder / name).read_bytes() == (
                root / "derived" / name
            ).read_bytes()
        chart = chart08.render(folder)
        ET.fromstring(chart)
        assert chart == (root / "derived/results.svg").read_text()
    print("Three CSVs, JSON and SVG reproduced")
