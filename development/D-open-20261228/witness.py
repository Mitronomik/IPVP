"""Constructive capacity check only, with full access to the target function."""

from itertools import product
import json
from pathlib import Path
import numpy as np
from engine import RNN, rng


def interaction(address, contacts, signs):
    """Finite world. Address selects material. All contact signs contribute."""
    index = 0
    for bit in address:
        index = 2 * index + int(bit)
    return signs[index] * int(np.prod(contacts, dtype=object))


def cases(k, signs):
    for bits in product(range(4), repeat=k):
        address = [z // 2 for z in bits]
        contacts = [2 * (z % 2) - 1 for z in bits]
        yield [(2 * z - 3) / 5 for z in bits], interaction(address, contacts, signs)


def restore(spec):
    theta = np.array(spec["thresholds"])
    m = RNN.new(1, rng(0)).grow(len(theta), rng(1))
    for w in m.arrays():
        w.fill(0.0)
    m.A[0, 2] = 1.0
    m.B[0, 0] = 0.1
    m.B[1:, 0] = spec["scale"]
    m.b[1:] = -spec["scale"] * theta
    m.C[0, 1:] = spec["readout"]
    m.c[0] = spec["bias"]
    return m


def construct(k):
    signs = rng(6000, k).choice([-1, 1], 2**k).tolist()
    cmds, targets = zip(*cases(k, signs))
    inputs = np.zeros((len(cmds), k + 1, 4))
    inputs[:, :k, 2] = cmds
    h = np.zeros(len(cmds))
    for a in inputs[:, :k, 2].T:
        h = np.tanh(0.1 * h + a)
    idx = h.argsort()
    z = h[idx]
    gap = float(np.min(np.diff(z)))
    assert gap > 0
    y = np.array(targets)[idx]
    spec = dict(
        k=k,
        signs=signs,
        thresholds=((z[:-1] + z[1:]) / 2).tolist(),
        readout=(np.diff(y) / 2).tolist(),
        bias=float((y[0] + y[-1]) / 2),
        scale=float(np.log(8 * len(z)) / gap),
    )
    m = restore(spec)
    pred = m.forward(inputs)[0][:, -1, 0]
    error = float(np.max(abs(pred - targets)))
    assert error < 0.5
    return dict(
        weights=spec, histories=len(z), units=m.n, params=m.params, max_error=error
    )


if __name__ == "__main__":
    data = [construct(k) for k in range(1, 5)]
    print([{k: v for k, v in x.items() if k != "weights"} for x in data])
    Path("witness.json").write_text(json.dumps(data, indent=2) + "\n")
