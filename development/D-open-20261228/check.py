"""Scoped integrity and connectivity audit, also for a partial checkout."""

import gzip
import json
import sys
from pathlib import Path
import numpy as np
from engine import Model

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[1] / "tools"))


def main():
    from verify import verify

    print(verify(here / "SHA256SUMS"), "manifest entries OK")
    count = 0
    for stage in ["C", "M", "A", "R", "cost"]:
        for line in gzip.open(here / (stage + ".jsonl.gz")):
            r = json.loads(line)
            for s in r["checkpoints"]:
                m = Model.load(s)
                arrays = [m.core.A, m.core.B, m.core.C] + [
                    a for layer in m.layers for a in layer
                ]
                assert all(np.isfinite(a).all() for a in arrays)
                assert sum(np.count_nonzero(a) for a in arrays) == m.edges
                count += 1
    assert count == 1840
    print(count, "fully connected checkpoints")


if __name__ == "__main__":
    main()
