"""Verify manifests and reproduce all three panels, including shadow branches."""

from pathlib import Path
import sys
import platform
import json
import numpy as np
import run
import stream
import revisit
from doubt import INDEX

sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from verify import verify


def audit():
    receipt = dict(
        python=platform.python_version(),
        numpy=np.__version__,
        exact={},
        test_predictions=0,
        stream_decisions=0,
    )

    def compare(key, data):
        with np.load(f"raw/{key}.npz", allow_pickle=False) as f:
            assert set(f.files) == set(data)
            for name, v in data.items():
                assert np.isfinite(v).all()
                np.testing.assert_equal(v, f[name], err_msg=key + " " + name)
        receipt["exact"][key] = len(data)
        if "potential" in data:
            i = np.arange(len(data["p"]))
            a, b = data["a"], data["b"]
            grid = data["potential"]
            np.testing.assert_equal(grid[:, 0], data["p"][:, 0])
            np.testing.assert_equal(grid[i, a], data["p"][:, 1])
            np.testing.assert_equal(grid[i, INDEX[a, b]], data["p"][:, 2])
            assert np.all(a != b)
            if key.endswith("U"):
                for k in ("p", "count", "a", "b"):
                    np.testing.assert_equal(data[k][::2], data[k][1::2])
            receipt["test_predictions"] += len(i)
        if key.endswith(("-switch", "-stable")):
            for k, v in data.items():
                if k.endswith("_p"):
                    receipt["stream_decisions"] += v.size

    for r in [1, 2]:
        run.run(r, compare)
    stream.run(compare)
    revisit.run(compare)
    assert len(receipt["exact"]) == 24
    print(receipt)
    if "--record" in sys.argv:
        Path("audit.json").write_text(json.dumps(receipt, indent=2) + "\n")
    else:
        assert json.loads(Path("audit.json").read_text()) == receipt


if __name__ == "__main__":
    if "--record" not in sys.argv:
        print(verify(Path(__file__).resolve().with_name("SHA256SUMS")), "files OK")
    audit()
