"""Independent replay of observation selection and the H25 routing criteria."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import ttest_1samp

MODES = "full threshold repeat current archive alternate nohistory forced hold seed1 seed2 seed3".split()
WORLDS = "stableA stableB memoryA memoryB sensorA sensorB physicalA physicalB MS_A MS_B SM_A SM_B".split()
eq = np.testing.assert_array_equal


def close(got, expected):
    np.testing.assert_allclose(got, expected, rtol=1e-10, atol=1e-14, equal_nan=False)


def replay(d, s):
    q, rt = d["check"], d["route"]
    assert q.shape == rt.shape == (128, 12, 8, 12)
    assert np.isin(q, [0, 1, 2]).all() and np.isin(rt, [0, 1, 2, 3]).all()
    assert np.all(rt[..., 7] > 0) and np.all(rt[..., 8] == 0)
    eq(q[..., 1], np.where(d["sensor"] == d["cue"], 0, 2))
    eq(q[..., 2], 0)
    eq(q[..., 3], 2)
    eq(q[..., 4], 1)
    eq(q[..., 8], 0)
    eq(q[:, :, ::2, 5], 2)
    eq(q[:, :, 1::2, 5], 1)
    for i in (0, 1):
        for j in (2, 4, 6, 8, 10):
            for key in ("cue", "loc", "alarm", "sigma"):
                eq(d[key][:, i], d[key][:, i+j])
            for key in ("check", "route", "action", "J", "sensor", "answer", "verdict"):
                eq(d[key][:, i, :s], d[key][:, i+j, :s])
                if j >= 8:
                    eq(d[key][:, i+j, :6], d[key][:, i+j-6, :6])
            eq(q[:, i+2, s], q[:, i+j, s])
            eq(d["pre"][:, i+2, s], d["pre"][:, i+j, s])
            eq(d["sensor"][:, i+2], d["sensor"][:, i+j])
            if j >= 8:
                for key in ("check", "pre"):
                    eq(d[key][:, i+j, 6], d[key][:, i+j-6, 6])
    current = np.zeros((128, 12, 12), dtype=int)
    changes = np.zeros_like(q, dtype=bool)
    physical = np.empty_like(d["J"])
    bad = np.empty_like(changes)
    row, w, policy = np.indices(current.shape)
    for t in range(8):
        paid = d["answer"][row, w, t, q[:, :, t]]
        labels = (d["cue"][:, :, t, None], d["sensor"][:, :, t, None], paid)
        options = [current]
        for x in labels:
            options.append(np.where(x == 0, d["loc"][:, :, t, None]+1, np.where(x == 1, 7, 8)))
        active = np.choose(rt[:, :, t], options)
        eq(active, d["action"][:, :, t])
        changes[:, :, t] = active != current
        current = active
        kind = np.array([-1, 0, 0, 0, 0, 0, 0, 1, 2])[active]
        bad[:, :, t] = kind != d["cause"][:, :, t, None]
        physical[:, :, t] = d["loss"][row, w, t, active]
    total = physical + .0012 + changes*.00025
    close(d["J"], total)
    return dict(seeds=d["seeds"], mse=physical.mean(2), changed=changes.sum(2), J=total.mean(2),
                choices=np.eye(3, dtype=int)[q].sum(2), bad_class=bad,
                bad_verdict=d["fault"][..., None] != d["verdict"])


def reconstruct(d, panel):
    base, s = (251101, 1) if panel == "test" else (251201, 2)
    eq(d["seeds"], [(base+n//32, n%32) for n in range(128)])
    eq(d["modes"], MODES)
    eq(d["worlds"], WORLDS)
    a = replay(d, s)
    obs = np.zeros((4, 128, 2), int)
    shift = np.zeros(128)
    majority = np.zeros(128)
    for i in range(128):
        for orientation in (0, 1):
            good, fail = orientation, orientation+2
            f = d["cue"][i, fail, s] != d["sensor"][i, fail, s]
            g = d["cue"][i, good, s] == d["sensor"][i, good, s]
            u = int(d["check"][i, fail, s, 0] != 0)
            v = int(d["check"][i, good, s, 0] != 0)
            obs[:, i, orientation] = f, g, u, v
            if f:
                majority[i] += .25 if u else -.25
                if g:
                    shift[i] += (u-v)/2
    a.update(dict(zip("FGUV", obs)), response=shift, majority=majority)
    # Equal weight per time, first average each orientation together with its mirror.
    loss = np.zeros((128, 12))
    for t in range(s, 8):
        pairs = (2, 4, 6) if t <= 5 else (2, 4, 6, 8, 10)
        for w in pairs:
            loss += (d["J"][:, w, t]+d["J"][:, w+1, t])/(2*len(pairs)*(8-s))
    a["weighted"] = loss
    for j in range(1, 6):
        a[MODES[j]] = loss[:, j]-loss[:, 0]
    for w in range(2):
        a[WORLDS[w]] = a["J"][:, w, 1]-a["J"][:, w, 0]+.0002
    return a


def recompute(row, x):
    close(row["mean"], x.mean())
    series = x.reshape(4, 32).mean(axis=-1)
    close(row["series"], series)
    assert row["positive"] == np.count_nonzero(x > 0) and row["negative"] == np.count_nonzero(x < 0)
    if np.min(x) == np.max(x):
        low = high = x[0]
        p = float(x[0] == 0.)
    else:
        test = ttest_1samp(x, popmean=0.)
        low, high = test.confidence_interval()
        p = float(test.pvalue)
    close([row["low"], row["high"], row["p"]], [low, high, p])
    return p, bool(low > 0 and np.count_nonzero(series > 0) >= 3)


def family(table, raw, names):
    assert set(table) == set(names)
    tests = {k: recompute(table[k], raw[k]) for k in names}
    passed = []
    for k, (p, rest) in tests.items():
        # Holm, allowing repeated p-values.
        adj = min(1., max(q*sum(v >= q for v, _ in tests.values())
                          for q, _ in tests.values() if q <= p))
        close(table[k]["holm"], adj)
        flag = rest and adj <= .05
        assert table[k]["passed"] == flag
        passed.append(flag)
    return all(passed)


def verify(summary, raw, d, panel):
    expected = reconstruct(d, panel)
    assert set(raw) == set(expected)
    for k in expected:
        close(raw[k], expected[k])
    f, g, u, v = (expected[k] for k in "FGUV")
    assert summary["counts"] == dict(conflict=f.sum(), independent=(u*f).sum(), pairs=(f*g).sum(),
                                     conflict_independent=(u*f*g).sum(), agreement_independent=(v*f*g).sum())
    for w in range(2):
        J = d["J"][:, w]
        recompute(summary["without_margin"][WORLDS[w]], J[:, :, 1].mean(axis=1)-J[:, :, 0].mean(axis=1))
    for j, mode in enumerate(MODES):
        stats = summary["policy"][mode]
        for k in ("changed", "mse", "J", "choices"):
            close(stats[k], expected[k][:, :, j].mean(axis=0))
        close(stats["weighted"], expected["weighted"][:, j].mean())
    ok = family(summary["main"], raw, ("response", "majority", "repeat"))
    practical = family(summary["controls"], raw, ["threshold", "current", "archive", "alternate"]+WORLDS[:2])
    assert summary["primary"] == ok and summary["practical"] == (ok and practical)
    return ok, ok and practical


def audit(root, out):
    report = json.loads((out / "summary.json").read_text())
    eq(report["modes"], MODES)
    eq(report["worlds"], WORLDS)
    assert report["margin"] == .0002
    checks = []
    with np.load(out / "paired.npz", allow_pickle=False) as archive:
        assert all(k.startswith(("test_", "confirm_")) for k in archive.files)
        for panel in ("test", "confirm"):
            path = root / (panel + ".npz")
            assert report["inputs"][path.name] == sha256(path.read_bytes()).hexdigest()
            with np.load(path, allow_pickle=False) as data:
                raw = {k.split("_", 1)[1]: archive[k] for k in archive.files if k.startswith(panel+"_")}
                checks.append(verify(report[panel], raw, dict(data), panel))
            print(panel, "128 lines, 12 worlds, 12 policies, 147456 steps, 9 contrasts verified")
    assert report["primary"] == all(x[0] for x in checks)
    assert report["practical"] == report["passed"] == all(x[1] for x in checks)


if __name__ == "__main__":
    if len(sys.argv) != 3 or not __debug__:
        raise SystemExit("python3 -B audit25.py LIFE_RESULTS RESULTS")
    audit(*map(Path, sys.argv[1:]))
