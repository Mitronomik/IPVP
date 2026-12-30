"""Reproduce the first composed episode and resume after the first block."""

from pathlib import Path
import json
import numpy as np
from agent13 import Developer, load_gate, mse, OPS
from life13 import setup

SNAP = Path("session.json")


def start():
    return setup(816001, 3, load_gate("raw/train810001.npz"), "agent")


def checkpoint():
    agent, batches, _ = start()
    agent.step(*batches[0])
    return json.dumps(agent.state(), indent=2, allow_nan=False) + "\n"


def replay():
    a, batches, exam = start()
    b = Developer.load(json.loads(SNAP.read_text()), a.net)
    with np.load("raw/life810001.npz") as f:
        rows = f["rows"][0, 3, 0]
        weights = f["weights"][0, 3]
    for i, chunk in enumerate(batches):
        old = a.step(*chunk)
        m = a.graph
        h = a.history[-1]
        e = mse(m, *exam)
        flat = np.concatenate([w.ravel() for _, w in m.blocks] + [m.c.ravel()])
        np.testing.assert_array_equal(flat, weights[i, : len(flat)])
        np.testing.assert_array_equal(
            [h["action"], h["veto"], e, mse(old, *exam)], rows[i, :4]
        )
        print(
            OPS[h["action"]],
            "scope veto",
            h["veto"],
            "shape",
            m.shape(),
            "MSE",
            e,
            "previous graph",
            mse(old, *exam),
        )
        if i == 0:
            assert b.state() == a.state()
        else:
            b.step(*chunk)
    assert a.state() == b.state()
    return b


if __name__ == "__main__":
    replay()
