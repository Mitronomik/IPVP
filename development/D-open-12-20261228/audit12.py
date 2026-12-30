"""Audit the local research series and the interactive rollback example."""

import sys
from pathlib import Path
from agent12 import PREV
from demo12 import replay, checkpoint, SNAP
from measure12 import report

sys.path.append(str(PREV.parents[1] / "tools"))
from verify import verify  # noqa: E402

if __name__ == "__main__":
    for directory in (
        PREV.parent / "D-open-10-20261228",
        PREV,
        Path(__file__).resolve().parent,
    ):
        print(directory.name, verify(directory / "SHA256SUMS"), "verified")
    assert report() == Path("summary.json").read_text()
    assert checkpoint() == SNAP.read_text()
    replay()
