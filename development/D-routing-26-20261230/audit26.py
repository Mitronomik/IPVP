"""Independent replay of observation selection and the H26 routing criteria."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import ttest_1samp

MODES = "full threshold repeat current archive alternate nohistory forced hold seed1 seed2 seed3 closed h25".split()
WORLDS = "stableA stableB memoryA memoryB sensorA sensorB physicalA physicalB MS_A MS_B SM_A SM_B".split()
eq = np.testing.assert_array_equal


def close(got, expected):
    np.testing.assert_allclose(got, expected, rtol=1e-10, atol=1e-14, equal_nan=False)


def replay(d, s):
    q, rt = d["check"], d["route"]
    assert q.shape == rt.shape == (128, 12, 8, 14)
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
    current = np.zeros((128, 12, 14), dtype=int)
    changes = np.zeros_like(q, dtype=bool)
    physical = np.empty_like(d["J"])
    bad = np.empty_like(changes)
    row, w, _ = np.indices(current.shape)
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
    base, s = (261101, 1) if panel == "test" else (261201, 2)
    eq(d["seeds"], [(base+n//32, n%32) for n in range(128)])
    eq(d["modes"], MODES)
    eq(d["worlds"], WORLDS)
    a = replay(d, s)
    for k in ("bad_class", "bad_verdict"):
        del a[k]
    q = d["check"][..., 0]
    alt = d["check"][..., 12]
    miss = d["missing"]
    menu = d["offers"]
    for w in range(12):
        eq(menu[:, w], menu[:, 0])
        eq(miss[:, w], miss[:, 0])
    eq(np.sort(np.dstack((menu[:, 0], miss[:, 0, :, None])), axis=-1),
       np.broadcast_to(np.arange(3), (128, 8, 3)))
    assert (alt != miss).all()
    restricted = np.empty_like(q)
    gap, diff = np.empty(q.shape), np.zeros(q.shape)
    diagnosis = np.zeros_like(q)
    for i, w in np.ndindex(128, 12):
        same = True
        for t in range(8):
            ix = i, w, t
            scores = d["scores"][ix]
            actual = q[ix]
            assert min(range(3), key=scores.__getitem__) == actual
            other = min(sorted(menu[ix]), key=scores.__getitem__)
            restricted[ix] = other
            if same:
                assert alt[ix] == other
            same = same and actual == other
            one = d["fork_J"][ix]
            gap[ix] = min(one[k] for k in menu[ix])-one[miss[ix]]
            diff[ix] = one[other]-one[actual]
            assert abs(one[actual]-d["J"][ix][0]) < 2e-15
            fault = d["fault"][ix]
            v = d["fork_verdict"][ix]
            diagnosis[ix] = int(v[actual] == fault)-int(v[other] == fault)
    eq(d["fork_post"].argmax(axis=-1), d["fork_verdict"])
    for k in range(3):
        close(d["post"][q == k], d["fork_post"][..., k, :][q == k])
        eq(d["verdict"][..., 0][q == k], d["fork_verdict"][..., k][q == k])
    x, valid = q == miss, gap > 1e-12
    a.update(requested=x, restricted=restricted, delta=diff, gap=gap, diagnostic_gain=diagnosis, opportunity=valid)
    # Integrate each step separately. With all means evaluated inside a line,
    # average the centered cross-product to obtain the selection contrast.
    def avg(z):
        return sum(z[:, 2:(8 if t < 6 else 12), t].mean(1) for t in range(s, 8))/(8-s)
    rate, available = avg(x), avg(valid)
    centered = (x-rate[:, None, None])*(valid-available[:, None, None])
    loss = avg(d["J"])
    a.update(rate=rate, available=available, found=avg(x & valid), selective=avg(centered),
             weighted=loss, local=avg(diff))
    for j in (1, 3, 5, 12, 13):
        a[MODES[j]] = loss[:, j]-loss[:, 0]
    for w in range(2):
        a[WORLDS[w]] = a["J"][:, w, 12]-a["J"][:, w, 0]+.0002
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
    x, useful, gain = [expected[k] for k in ("requested", "opportunity", "delta")]
    assert summary["counts"] == dict(total=x.size, requests=x.sum(), available=useful.sum(),
                                      found=(x & useful).sum(), benefit=(gain > 1e-12).sum(),
                                      harm=(gain < -1e-12).sum(), tie=(x & (abs(gain) <= 1e-12)).sum())
    for w in range(2):
        # Use the saved per-policy means after their independent tolerance check.
        # A different floating summation order can change the sign of a descriptive tie.
        J = raw["J"][:, w]
        recompute(summary["without_margin"][WORLDS[w]], J[:, 12]-J[:, 0])
    for j, mode in enumerate(MODES):
        stats = summary["policy"][mode]
        for k in ("changed", "mse", "J", "choices"):
            close(stats[k], expected[k][:, :, j].mean(axis=0))
        close(stats["weighted"], expected["weighted"][:, j].mean())
    ok = family(summary["main"], raw, ("selective", "local", "closed"))
    practical = family(summary["controls"], raw, ["threshold", "current", "alternate", "h25"]+WORLDS[:2])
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
            print(panel, "128 lines, 12 worlds, 14 policies, 172032 steps, 9 contrasts verified")
    assert report["primary"] == all(x[0] for x in checks)
    assert report["practical"] == report["passed"] == all(x[1] for x in checks)


if __name__ == "__main__":
    if len(sys.argv) != 3 or not __debug__:
        raise SystemExit("python3 -B audit26.py LIFE_RESULTS RESULTS")
    audit(*map(Path, sys.argv[1:]))
