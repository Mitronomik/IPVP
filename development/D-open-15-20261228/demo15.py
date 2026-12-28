"""Resume the first 15B agent after 1000 predictions, across a concealed return."""

from pathlib import Path
import json
import numpy as np
from follow15 import Recent
from world15 import segment, policy

SNAP = Path("session.json")
BASE = 1010001
SEED = BASE + 6000
MID = 1000


def network():
    with np.load(f"raw/train{BASE}.npz") as f:
        return policy(f)


def replay(save=False):
    net = network()
    a = Recent("learned", net)
    x, y, target, _, _ = segment(SEED, "open")
    with np.load(f"recent/open{BASE}.npz") as f:
        err = f["0_err"][0]
        width = f["0_width"][0]
    for i, (u, v) in enumerate(zip(x, y)):
        if i == MID:
            if save:
                return json.dumps(a.state(), indent=2, allow_nan=False) + "\n"
            b = Recent.load(json.loads(SNAP.read_text()), net)
            assert b.state() == a.state()
        pred, row = a.step(u, v)
        assert np.mean((pred - target[i]) ** 2) == err[i] and len(a.keys) == width[i]
        if i >= MID:
            pred2, row2 = b.step(u, v)
            np.testing.assert_array_equal(pred, pred2)
            assert row == row2
            if row["alarm"] or row["recall"] >= 0:
                print(
                    i + 1,
                    "alarm",
                    row["alarm"],
                    "recalled",
                    row["recall"],
                    "active",
                    a.keys,
                )
    assert a.state() == b.state()
    print("verified", a.t, "observations", len(a.archive), "archive items")
    return b


if __name__ == "__main__":
    replay()
