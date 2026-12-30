"""Exact comparison after decompressing binary and CSV containers."""
import gzip
from pathlib import Path
import sys
import numpy as np


def compare(original, replay):
    summary = "results/summary.json"
    assert (original/summary).read_bytes() == (replay/summary).read_bytes()
    print("summary.json identical")
    for panel in ["test", "confirm"]:
        path = "results/"+panel+".npz"
        with np.load(original/path, allow_pickle=False) as left, np.load(replay/path, allow_pickle=False) as right:
            assert sorted(left.files) == sorted(right.files)
            for key in left.files:
                np.testing.assert_array_equal(left[key], right[key], strict=True)
            print(path, len(left.files), "arrays identical")
    tables = sorted(p.name for p in (original/"tables").glob("*.csv*"))
    assert len(tables) == 8 and tables == sorted(p.name for p in (replay/"tables").glob("*.csv*"))
    for name in tables:
        left, right = [(folder/"tables"/name).read_bytes() for folder in (original, replay)]
        if name.endswith(".gz"):
            left, right = gzip.decompress(left), gzip.decompress(right)
        assert left == right, name
        print(name, len(left.splitlines())-1, "identical records")


if __name__ == "__main__":
    if len(sys.argv) != 3 or not __debug__:
        raise SystemExit("python3 -B compare24.py ORIGINAL_DIR REPLAY_DIR")
    compare(*map(Path, sys.argv[1:]))
