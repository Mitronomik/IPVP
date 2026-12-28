"""Exact independent rerun of both protocols; no changes to recorded archives."""

import tempfile
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
import numpy as np
import trial09
import score09
import follow09
from scope09 import FITS

sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from verify import verify


def compare(path, actual):
    with np.load(path, allow_pickle=False) as archive:
        assert set(archive.files) == set(actual)
        for k, v in actual.items():
            np.testing.assert_array_equal(archive[k], v, strict=True, err_msg=k)
    print(path, len(actual), "arrays reproduced", flush=True)


def replay():
    reports = {}
    for seed in FITS:
        compare(f"raw/{seed}.npz", trial09.run(seed))
        archive, reports[seed] = follow09.run(seed)
        compare(f"exposure/{seed}.npz", archive)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        score09.write(folder)
        with np.load(folder / "worlds.npz") as f:
            compare("derived/worlds.npz", dict(f))
        for filename in ("summary.json", "contrasts.csv"):
            assert (folder / filename).read_bytes() == (
                Path("derived") / filename
            ).read_bytes()
        follow09.summary(folder, reports)
        for filename in ("summary.json", "effects.csv"):
            assert (folder / filename).read_bytes() == (
                Path("exposure") / filename
            ).read_bytes()
        print("Primary and follow-up JSON and CSV reports reproduced")


def manifest():
    import chart09

    assert Path.cwd() == Path(__file__).resolve().parent
    print("verified", verify(Path("SHA256SUMS").resolve()), "entries")
    chart = chart09.render()
    ET.fromstring(chart)
    assert chart == Path("scope.svg").read_text()
    print("Chart reproduced")


if __name__ == "__main__":
    manifest()
    replay()
