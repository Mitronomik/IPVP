"""Recompute the live curves from saved graphs. Inspect feedback and resume a pending decision."""

import sys
import json
from pathlib import Path
import numpy as np
from agent17 import PREV, RATE, SPACE, Graph, make, Adaptive
from trial17 import FIELDS
from world17 import Stream, SEEDS, MODES, network
from measure17 import report

sys.path.append(str(PREV.parents[1] / "tools"))
from verify import verify  # noqa: E402

SNAP = Path("session.json")


def graphs(row):
    i = 0
    while i < len(row):
        t, k, e = map(int, row[i : i + 3])
        i += 3
        keys = tuple(map(int, row[i : i + k]))
        i += k
        src = tuple(map(int, row[i : i + k]))
        i += k
        edge = tuple(map(int, row[i : i + e]))
        i += e
        num = 2 * (4 + 2 * k + (4 if e else 0))
        w = row[i : i + num].reshape(-1, 2)
        i += num
        yield t, Graph(keys, w, src, edge)
    assert i == len(row)


def inspect(z, w):
    m = z["metrics"]
    assert np.isfinite(m).all()
    assert (m[:, FIELDS.index("peak")] <= SPACE).all()
    assert (m[:, FIELDS.index("used")] <= RATE * len(w.x)).all()
    np.testing.assert_array_equal(w.cuts, z["cuts"])
    np.testing.assert_array_equal(w.kinds, z["kinds"])
    events = z["events"]
    active = events[events[:, 0] == 0]
    states = list(graphs(z["graphs"]))
    assert len(states) == len(active)
    preds = np.zeros_like(w.target)
    for i, ((t, g), event) in enumerate(zip(states, active)):
        assert t == event[1] and g.width == event[7]
        end = states[i + 1][0] if i + 1 < len(states) else len(w.x)
        if end > t:
            preds[t:end] = g.predict(w.x[t:end])
    err = ((preds - w.target) ** 2).mean(1)
    np.testing.assert_allclose(err.mean(), m[0, 0], rtol=1e-10)
    np.testing.assert_allclose(
        [err[t : t + 32].mean() for t in w.cuts[:-1]], z["early"][0], rtol=1e-10
    )
    edits = active[active[:, 4] == 1]
    assert len(edits) == len(z["decisions"])
    assert len(z["feedback"]) == sum(edits[:, 1] + 6 <= len(w.x))
    vals = []
    for ev, menu, row in zip(edits, z["decisions"], z["feedback"]):
        t, ix, base = map(int, row[:3])
        assert t == ev[1] == menu[0] and ix == ev[5] and base == ev[6]
        np.testing.assert_array_equal(row[3:] >= 0, menu[1:])
        if len(w.laws) > 1 and t > w.cuts[14]:
            vals.append([row[3 + base] - row[3 + ix], ix != base])
    if vals:
        np.testing.assert_allclose(np.mean(vals, axis=0), m[0, 9:11])
    assert len(vals) == m[0, 11]


def replay(save=False):
    base = SEEDS[0]
    seed = base + 100
    net = network(base)
    a = make("online", net, seed)
    w = Stream(seed, "mixed")
    b = None
    for i, (x, y) in enumerate(zip(w.x, w.y)):
        if (
            i >= 1000
            and a.pending is not None
            and a.pending["count"] == 3
            and b is None
        ):
            state = json.dumps(a.state(), allow_nan=False, indent=2) + "\n"
            if save:
                return state
            assert state == SNAP.read_text()
            b = Adaptive.load(json.loads(state), net)
            print("resuming at", i)
        pred, ev, done = a.step(x, y)
        if b is not None:
            q, ev2, r = b.step(x, y)
            np.testing.assert_array_equal(q, pred)
            assert ev == ev2 and (r is None) == (done is None)
            if r is not None:
                assert r[:4] == done[:4]
                np.testing.assert_array_equal(r[-1], done[-1])
    assert b is not None and a.state() == b.state()
    with np.load(f"raw/mixed{base}.npz") as f:
        np.testing.assert_array_equal(a.judge.vector(), f["0_end"])
    print("verified continuation", a.t, a.judge.steps)


def audit():
    count = 0
    for mode in MODES:
        for seed in SEEDS:
            with np.load(f"raw/{mode}{seed}.npz", allow_pickle=False) as f:
                count += len(f.files)
                for i in range(12):
                    z = {
                        k.split("_", 1)[1]: f[k]
                        for k in f.files
                        if k.startswith(f"{i}_")
                    }
                    inspect(z, Stream(seed + 100 + i, mode))
    print("verified arrays", count)
    assert report() == Path("summary.json").read_text()
    replay()


if __name__ == "__main__":
    for directory in (PREV, Path(__file__).resolve().parent):
        print(directory.name, verify(directory / "SHA256SUMS"), "verified")
    audit()
