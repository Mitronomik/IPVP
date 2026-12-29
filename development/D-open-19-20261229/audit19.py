"""Reconstruct forecasts and validate programs, rewards and replay from a live checkpoint."""

import json
from pathlib import Path
import sys
import numpy as np
from agent19 import Graph, Chain, Builder, OPS, PREV, RATE, SPACE, HORIZON
from world19 import World, SEEDS, MODES
from trial19 import FIELDS
from measure19 import report
from transfer19 import report as second, menus

sys.path.append(str(PREV.parents[1] / "tools"))
from verify import verify  # noqa: E402

SNAP = Path("session.json")


def load(z, k):
    return json.loads(z[k].tobytes())


def check(w, z, menu=None):
    np.testing.assert_array_equal(w.cuts, z["cuts"])
    m = z["metrics"]
    assert np.isfinite(m).all()
    assert (m[:, FIELDS.index("spent")] <= len(w.x) * RATE).all()
    assert (m[:, FIELDS.index("peak")] <= SPACE).all()
    states = load(z, "graphs")
    changes = z["events"][z["events"][:, 0] == 0]
    assert len(changes) == len(states)
    preds = np.zeros_like(w.target)
    for i, ((t, g), ev) in enumerate(zip(states, changes)):
        end = states[i + 1][0] if i + 1 < len(states) else len(w.x)
        obj = (Chain if isinstance(g[0], str) else Graph).load(g)
        assert obj.width == ev[4] and t == ev[1]
        if end > t:
            preds[t:end] = obj.predict(w.x[t:end])
    err = ((preds - w.target) ** 2).mean(1)
    np.testing.assert_allclose(err.mean(), m[0, 0], rtol=1e-10)
    np.testing.assert_allclose(
        [err[t : t + 32].mean() for t in w.cuts[:-1]], z["early"][0], rtol=1e-10
    )
    book = load(z, "bank")
    birth = {}
    for t, when, word, axis, gain, new in load(z, "feedback"):
        assert t == when + HORIZON
        if new:
            assert gain >= 0.02 and len(word) >= 2 and word not in birth
            birth[word] = (t, axis)
    assert set(birth) == set(book["0"][0])
    for t, word, axis, origin, opts in load(z, "decisions"):
        assert set(word) <= set(OPS) and len(opts) <= 6
        if origin == "stored":
            if menu is None:
                assert birth[word][0] <= t
            else:
                assert word in menu[0]
    if menu is not None:
        assert all(book[str(p)] == [[], {}, seq] for p, seq in enumerate(menu))
    return len(z)


def replay(save=False):
    w = World(SEEDS[0] + 100)
    a = Builder("library", w.seed)
    b = None
    for i, (x, y) in enumerate(zip(w.x, w.y)):
        if i >= 800 and a.pending and a.pending["n"] == 3 and b is None:
            state = json.dumps(a.state(), indent=2, allow_nan=False) + "\n"
            if save:
                return state
            assert state == SNAP.read_text()
            b = Builder.load(json.loads(state))
            print("restored", i, len(a.book))
        p = a.step(x, y)
        if b is not None:
            q = b.step(x, y)
            np.testing.assert_array_equal(p[0], q[0])
            assert p[1:] == q[1:]
    assert b is not None and b.state() == a.state()
    with np.load(f"raw/mixed{SEEDS[0]}.npz") as f:
        np.testing.assert_array_equal(
            f["0_monitor"],
            np.r_[a.monitor.hidden.ravel(), a.monitor.w, a.monitor.inv.ravel()],
        )
    print("verified continuation", a.t, len(a.book))


def audit():
    count = 0
    for s in SEEDS:
        libraries = menus(s)
        for mode, offset in [
            *((v, 100) for v in MODES),
            ("linked", 500),
            ("unrelated", 900),
        ]:
            main = offset == 100
            folder = "raw" if main else "transfer"
            with np.load(f"{folder}/{mode}{s}.npz", allow_pickle=False) as f:
                for i in range(5 if mode in ("stable", "noise") else 10):
                    w = World(
                        s + i + offset,
                        mode if main else "mixed",
                        source=s + i + 100 if offset == 500 else None,
                    )
                    z = {
                        k.split("_", 1)[1]: f[k]
                        for k in f.files
                        if k.startswith(f"{i}_")
                    }
                    count += check(w, z, None if main else libraries[i])
    assert report() == Path("summary.json").read_text()
    assert second() == Path("transfer/summary.json").read_text()
    print("verified arrays", count)
    replay()


if __name__ == "__main__":
    for directory in (PREV, Path(__file__).resolve().parent):
        print(directory.name, verify(directory / "SHA256SUMS"), "verified")
    audit()
