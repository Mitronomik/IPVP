"""Recompute forecasts, validate the monitor's evidence, resume a paid probe."""

import sys
import json
from pathlib import Path
import numpy as np
from agent18 import PREV, RATE, SPACE, make, Search
from world18 import SEEDS, MODES, World, network
from measure18 import report
from trial18 import FIELDS
from audit17 import graphs

sys.path.append(str(PREV.parents[1] / "tools"))
from verify import verify  # noqa: E402

SNAP = Path("session.json")


def inspect(z, w, learning=True):
    m = z["metrics"]
    assert np.isfinite(m).all()
    assert (m[:, FIELDS.index("peak")] <= SPACE).all()
    assert (m[:, FIELDS.index("spent")] <= RATE * len(w.x)).all()
    np.testing.assert_array_equal(w.cuts, z["cuts"])
    np.testing.assert_array_equal(w.kinds, z["kinds"])
    events = z["events"]
    active = events[events[:, 0] == 0]
    states = list(graphs(z["graphs"]))
    assert len(states) == len(active) == len(z["trace"])
    pred = np.zeros_like(w.target)
    for i, ((t, g), ev) in enumerate(zip(states, active)):
        assert t == ev[1] == z["trace"][i, 0] and g.width == ev[9]
        end = states[i + 1][0] if i + 1 < len(states) else len(w.x)
        if end > t:
            pred[t:end] = g.predict(w.x[t:end])
    err = ((pred - w.target) ** 2).mean(1)
    np.testing.assert_allclose(err.mean(), m[0, 0], rtol=1e-10)
    np.testing.assert_allclose(
        [err[t : t + 32].mean() for t in w.cuts[:-1]], z["early"][0], rtol=1e-10
    )
    opened = z["check"][z["check"][:, 3] == 1]
    assert len(opened) == len(z["feedback"])
    assert (len(opened) if learning else 0) == m[0, FIELDS.index("updates")]
    if len(opened):
        np.testing.assert_array_equal(opened[:, 0], z["feedback"][:, 0])
        np.testing.assert_allclose(
            opened[:, -1], z["feedback"][:, 1], rtol=1e-10, atol=1e-12
        )
        np.testing.assert_array_equal(z["feedback"][:, 1], z["feedback"][:, 2])
    skipped = z["check"][z["check"][:, 3] == 0]
    assert set(skipped[:, 0]).isdisjoint(set(z["feedback"][:, 0]))


def replay(save=False):
    base = SEEDS[0]
    seed = base + 100
    net = network(base)
    a = make("learn", net, seed)
    w = World(seed, "mixed")
    b = None
    for i, (x, y) in enumerate(zip(w.x, w.y)):
        if i >= 1000 and a.probe is not None and a.probe["n"] == 3 and b is None:
            state = json.dumps(a.state(), allow_nan=False, indent=2) + "\n"
            if save:
                return state
            assert state == SNAP.read_text()
            b = Search.load(json.loads(state), net)
            print("restored", i, a.monitor.updates)
        pred, ev, decision, feedback = a.step(x, y)
        if b is not None:
            q, ev2, d2, f2 = b.step(x, y)
            np.testing.assert_array_equal(q, pred)
            assert ev == ev2 and feedback == f2
            assert (decision is None) == (d2 is None)
            if d2 is not None:
                assert decision[:-1] == d2[:-1]
    assert b is not None and a.state() == b.state()
    with np.load(f"raw/mixed{base}.npz") as f:
        np.testing.assert_array_equal(
            np.r_[a.monitor.hidden.ravel(), a.monitor.w, a.monitor.inv.ravel()],
            f["0_monitor"],
        )
    print("verified continuation", a.t, a.monitor.updates)


def audit():
    count = 0
    for mode in MODES:
        for seed in SEEDS:
            with np.load(f"raw/{mode}{seed}.npz", allow_pickle=False) as f:
                count += len(f.files)
                for i in range(10 if mode == "mixed" else 5):
                    z = {
                        k.split("_", 1)[1]: f[k]
                        for k in f.files
                        if k.startswith(f"{i}_")
                    }
                    inspect(z, World(seed + 100 + i, mode))
    print("verified arrays", count)
    assert report() == Path("summary.json").read_text()
    replay()
    from transfer18 import report as second
    from details18 import detail
    from chart18 import chart
    from agent18 import D, H

    count = 0
    for seed in SEEDS:
        with np.load(f"transfer/mixed{seed}.npz") as f, np.load(
            f"raw/mixed{seed}.npz"
        ) as src:
            count += len(f.files)
            for i in range(10):
                z = {k.split("_", 1)[1]: f[k] for k in f.files if k.startswith(f"{i}_")}
                inspect(z, World(seed + 500 + i, "mixed"), False)
                np.testing.assert_array_equal(
                    src[f"{i}_monitor"][: D * H + H], z["monitor"][: D * H + H]
                )
    print("verified transfer", count)
    assert second() == Path("transfer/summary.json").read_text()
    assert detail() == (
        Path("lives.csv").read_text(),
        Path("diagnostics.json").read_text(),
    )
    assert chart() == Path("effects.svg").read_text()


if __name__ == "__main__":
    for directory in (PREV, Path(__file__).resolve().parent):
        print(directory.name, verify(directory / "SHA256SUMS"), "verified")
    audit()
