"""Reconstruct paired labels only for the two archived H19 training partitions."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
H20 = ROOT / "imports/life-h20/20261230"
H19 = ROOT / "imports/life-h19/20261230"
sys.path.insert(0, str(H20))
import life20 as diagnosis  # noqa: E402

prev = diagnosis.prev
h = prev.h
ACTIONS = ("K", "R", "N", "GR", "GN")
PARTS = {"prior": ("diagnosis", 191001, 160), "terminal": ("routing", 190901, 48)}


def arrays(folder, name):
    with np.load(folder / "results" / (name + ".npz"), allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def digest(*values):
    check = sha256()
    for a in values:
        check.update(np.ascontiguousarray(a, dtype="<f8").tobytes())
    return np.frombuffer(check.digest(), dtype="u1")


def batch(ids, law, motor, t, key, count, old=False):
    x, y = h.d0.world(h.stream(*ids, t, key), count, 0 if old else law[t])
    if not old:
        x[..., 2:] = prev.rotate(x[..., 2:], (-motor[t]) % 4)
    return x, y


def rollout(ids, t, state, width, warm, law, motor, x, panel):
    net = diagnosis.state(width, state)

    def draw(key, count, old=False):
        return batch(ids, law, motor, t, key, count, old)

    check, past = draw(11, 24), draw(12, 16, True)
    np.testing.assert_allclose(
        h.measure(net, check, past)[0], x[:5], atol=1e-12, rtol=0
    )
    if t:
        replay = [batch(ids, law, motor, t - 1, 300 + j, 40) for j in range(4)]
    else:
        replay = [draw(100 + warm - 4 + j, 40, True) for j in range(4)]
    new = [draw(300 + j, 40) for j in range(4)]
    exam = [(draw(400 + j, 96), draw(500 + j, 96, True)) for j in range(4)]
    # Per-generation fingerprints of both optimization sets and both exams.
    hashes = np.stack(
        [[digest(*s) for s in group] for group in zip(replay, new, *zip(*exam))]
    )
    assert len({v.tobytes() for v in hashes.reshape(-1, 32)}) == 16
    book = np.full((5, 4, 4), np.nan)
    weights = np.full((4, 230), np.nan)
    for k in range(5 if width < 9 else 3):
        model = net.grow(3, h.stream(*ids, t, 30)) if k >= 3 else deepcopy(net)
        if k >= 3:
            np.testing.assert_allclose(
                net.forward(check[0])[0], model.forward(check[0])[0], atol=1e-12, rtol=0
            )
        for j, (current, old) in enumerate(exam):
            charge = 12000 if j == 0 else 0
            used, steps = 0, 0
            if k:
                data = (new if k in (2, 4) else replay)[j]
                used, steps = h.work(model, data, charge, 0)
            book[k, j] = model.loss(current), model.loss(old), used + charge, steps
        if k:
            weights[k - 1] = h.pack(model)
        if k in (2, 4):
            np.testing.assert_allclose(
                book[k], panel[0, int(k == 4)], atol=1e-12, rtol=0
            )
    np.testing.assert_array_equal(state, h.pack(net))
    return book, weights, hashes


def collect(job):
    part, offset, out = job
    other, base, n = PARTS[part]
    assert 0 <= offset < 4
    src = arrays(H19, part)
    graph = arrays(H19, part + "-graph")
    weights = arrays(H19, part + "-weights")
    peer = arrays(H20, other + "-raw")
    np.testing.assert_array_equal(weights["start"], peer["start"])
    seed = base + offset
    ix = np.flatnonzero(src["seeds"][:, 0] == seed)
    np.testing.assert_array_equal(src["seeds"][ix, 1], np.arange(n))
    ids = src["seeds"][ix]
    before = np.concatenate(
        (weights["start"][:, None], weights["weights"][:, :-1]), axis=1
    )
    width = np.rint(12 * graph["x"][ix, :, 0]).astype(int)
    records = [
        rollout(
            pair,
            t,
            before[i, t],
            int(width[u, t]),
            int(src["warm"][i]),
            src["law"][i],
            src["motor"][i],
            graph["x"][i, t],
            src["panel"][i, t],
        )
        for u, (i, pair) in enumerate(zip(ix, ids))
        for t in range(4)
    ]
    book, final, hashes = (
        np.stack(c).reshape(n, 4, *c[0].shape) for c in zip(*records)
    )
    for label, fields in [
        ("outcomes", dict(ledger=book, width=width, actions=np.array(ACTIONS))),
        ("endpoints", dict(weights=final)),
        ("blocks", dict(sha256=hashes)),
    ]:
        with (out / f"{label}-{seed}.npz").open("xb") as f:
            np.savez_compressed(f, seeds=ids, **fields)
    return seed, n * 4, int((width < 9).sum())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=3, choices=range(1, 5))
    args = parser.parse_args()
    if not __debug__:
        parser.error("Assertions required")
    args.out.mkdir(exist_ok=False, parents=True)
    jobs = [(part, k, args.out) for part in ("terminal", "prior") for k in range(4)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for seed, count, eligible in pool.map(collect, jobs):
            print(seed, count, eligible, flush=True)
