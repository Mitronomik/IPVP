"""Exact end-to-end replay, including every life and the partial-session checkpoint."""

import tempfile
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
import numpy as np
from lab10 import SEEDS, MODES
import active10
import life10
import calibrate10
import chart10
import measure10
import demo10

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
    for seed in SEEDS:
        net = active10.run(seed)
        compare(f"raw/{seed}.npz", net)
        for mode in MODES:
            a = net[mode + "_actions"]
            assert np.all(np.diff(np.sort(a, axis=-1), axis=-1) > 0)
            assert np.all((a >= 0) & (a < 12))
            assert np.all(net[mode + "_count"] <= 3)
        life = life10.run(seed, net)
        compare(f"life/{seed}.npz", life)

        def field(k):
            return life["rows"][..., life10.KEYS.index(k)]

        assert field("after").max() <= 32 and field("memory").max() <= 512
        assert field("after").min() >= 4 and field("queries").max() <= 3
        assert (field("after")[..., 0] != field("before")[..., 0]).any()
        assert np.all(field("queries") == field("queries")[..., :1])
        calibrated, reports[seed] = calibrate10.run(seed)
        compare(f"calibrated/{seed}.npz", calibrated)
        assert np.all(np.diff(calibrated["ys"]) >= 0)
        assert len(set(net["seeds"]) & set(calibrated["seeds"])) == 0
    assert calibrate10.summary(reports) == Path("calibrated/summary.json").read_text()
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        measure10.write(folder)
        for filename in ("summary.json", "contrasts.csv"):
            assert (folder / filename).read_bytes() == (
                Path("derived") / filename
            ).read_bytes()
    assert demo10.checkpoint() == demo10.CHECKPOINT.read_text()
    demo10.demonstration()
    print("All metrics, decisions, weights and mid-life resume verified")


def manifest():
    assert Path.cwd() == Path(__file__).resolve().parent
    print("verified", verify(Path("SHA256SUMS").resolve()), "entries")
    chart = chart10.render()
    ET.fromstring(chart)
    assert chart == Path("derived/trajectory.svg").read_text()
    print("Chart reproduced")


if __name__ == "__main__":
    manifest()
    replay()
