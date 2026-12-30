"""Independent check of both panels. No imports from the primary implementation."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import ttest_1samp

MODES = "full alwaysA alwaysB alternate ema nohistory nofeedback free hold seed1 seed2 seed3".split()
WORLDS = "stableA stableB swapA swapB memoryA memoryB physicalA physicalB bothA bothB jointA jointB".split()
PERIODS = "all from_s fault restored late_fault late_restored".split()
eq = np.testing.assert_array_equal


def close(got, expected):
    np.testing.assert_allclose(got, expected, rtol=1e-10, atol=1e-14, equal_nan=False)


def replay(d):
    """Time loop. Reconstruct the active correction and physical loss without stored actions."""
    route = d["route"]
    assert route.shape == (128, 12, 48, 12)
    assert np.isin(route, range(4)).all()
    assert not (route[:, :, 0] == 1).any() and not route[..., 8].any()
    assert ((route >= 2).sum(axis=2) <= 16).all()
    fixed = [i for i in range(12) if i not in (7, 8)]
    mse = np.empty_like(d["J"])
    changed = np.empty_like(route, dtype=bool)
    action = np.zeros((128, 12, 12), dtype=int)
    ema = np.full((128, 12, 2), .5)
    row, world = np.indices((128, 12))
    for t in range(48):
        rt = route[:, :, t]
        eq(rt[..., fixed] >= 2, t % 3 == 0)
        if t % 3 == 0:
            parity = t // 3 % 2
            eq(rt[..., 1], 2)
            eq(rt[..., 2], 3)
            eq(rt[..., 3], 2+parity)
            diff = ema[..., 0] - ema[..., 1]
            pick = np.select((diff > 0, diff < 0), (0, 1), parity)
            eq(rt[..., 4], pick+2)
            agree = d["diag"][row, world, t, pick] == d["cue"][:, :, t+1]
            ema[row, world, pick] = (ema[row, world, pick] + agree)/2
            reliability = d["pred"][:, :, t]
            eq(reliability[row, world, rt[..., 0]-1], reliability[..., 1:].max(axis=-1))
        new = d["proposal"][row[..., None], world[..., None], t, rt]
        next_action = np.where(new == -1, action, new)
        eq(next_action, d["action"][:, :, t])
        changed[:, :, t] = action != next_action
        mse[:, :, t] = d["loss"][row[..., None], world[..., None], t, next_action]
        action = next_action
    price = (route >= 2)*.0006 + changed*.00025
    close(d["J"], mse + price)
    return dict(mse=mse, J=mse + price, spent=route >= 2, A=route == 2, changed=changed)


def check_observations(d):
    r = d["route"]
    for i, (s, b) in enumerate(d["bounds"]):
        for w in range(2, 12):
            stable = w % 2
            for key in ("cue", "cause", "alarm", "sigma", "loss", "loc", "diag", "proposal",
                        "route", "action", "J"):
                assert np.array_equal(d[key][i, w, :s], d[key][i, stable, :s]), key
            if w not in (2, 3, 8, 9):
                continue
            for key in ("cue", "cause", "alarm", "sigma", "loss", "loc"):
                assert np.array_equal(d[key][i, w], d[key][i, stable]), key
            # Find the first *route* difference, then insist on a strictly earlier
            # difference of an observed reading on this policy's own path.
            for j in range(12):
                different = np.flatnonzero(r[i, w, :, j] != r[i, stable, :, j])
                if different.size:
                    k = different[0]
                    before = r[i, w, :k, j]
                    t = np.flatnonzero(before >= 2)
                    c = before[t]-2
                    assert (d["diag"][i, w, t, c] != d["diag"][i, stable, t, c]).any()


def reconstruct(d, panel):
    test = panel == "test"
    base = 241101 if test else 241201
    good = .9 if test else .8
    eq(d["seeds"], [(base+n//32, n%32) for n in range(128)])
    eq(d["modes"], MODES)
    eq(d["worlds"], WORLDS)
    check_observations(d)
    source = replay(d)
    n = len(d["seeds"])
    q = d["route"]
    addr = np.empty(q.shape[:3], dtype=int)
    periods, early = [], []
    for i, (s, b) in enumerate(d["bounds"]):
        assert (10 <= s <= 14 and 30 <= b <= 34) if test else (14 <= s <= 18 and 34 <= b <= 37)
        for w in range(12):
            addr[i, w] = 2 + w % 2
            if w // 2 in (1, 5):
                addr[i, w, s:b] = 3 - w % 2
            if w // 2 == 4:
                addr[i, w, s:b] = -1
        periods.append([(0, 48), (s, 48), (s, b), (b, 48), (b-9, b), (39, 48)])
        paid = [t for t in range(0, 48, 3)]
        early.append([[t for t in paid if t >= start][:3] for start in (s, b)])
    for c in (2, 3):
        np.testing.assert_allclose(d["reliability"][..., c-1], np.where(addr == c, good, 1/3),
                                   rtol=0., atol=1e-7)
    source["right"] = q == addr[..., None]
    source["wrong"] = q == (5-addr)[..., None]
    a = dict(bounds=d["bounds"], seeds=d["seeds"], ticks=np.array(early),
             early=np.stack([np.take(q[i], ticks, axis=1) for i, ticks in enumerate(early)]),
             lengths=np.array([[stop-start for start, stop in p] for p in periods]))
    for key, x in source.items():
        a[key] = np.empty((n, 12, 6, 12))
        for i in range(n):
            for k, (start, stop) in enumerate(periods[i]):
                block = x[i, :, start:stop]
                a[key][i, :, k] = block.mean(axis=1) if key in ("J", "mse") else block.sum(axis=1)
    # Recount eligible fixed purchases directly, without using period aggregates.
    counts = []
    for i, (s, b) in enumerate(d["bounds"]):
        mid = list(range(0, b, 3))[-3:]
        back = list(range(0, 48, 3))[-3:]
        def hits(first, times, switched):
            return sum(int(q[i, first+side, t, 0] == 2+(side ^ switched))
                       for t in times for side in (0, 1))
        counts.append([hits(2, mid, 1), hits(0, mid, 1), hits(2, back, 0)])
    x, c, r = np.array(counts).T
    a.update(X=x/6, C=c/6, R=r/6, track=(x-3)/6, recovered=(r-3)/6,
             switch=(x-c)/6, return_gain=(x+r-6)/6)
    diffs = np.array([(d["J"][i, 2:4, s:, 1:5]-d["J"][i, 2:4, s:, :1]).mean(axis=(0, 1))
                      for i, (s, _) in enumerate(d["bounds"])])
    for j in range(4):
        a[MODES[j+1]] = diffs[:, j]
    for w in (0, 1):
        a[WORLDS[w]] = (d["J"][:, w, :, w+1]-d["J"][:, w, :, 0]).mean(axis=1)+.0002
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
        if k not in ("J", "mse") and raw[k].dtype.kind in "iu":
            eq(raw[k], expected[k])
        else:
            close(raw[k], expected[k])
    for key in ("X", "C", "R"):
        close(summary["share"][key], expected[key].mean())
    for w in range(2):
        J = d["J"][:, w]
        recompute(summary["without_margin"][WORLDS[w]], J[:, :, w+1].mean(axis=1)-J[:, :, 0].mean(axis=1))
    for j, mode in enumerate(MODES):
        stats = summary["policy"][mode]
        for k in ("spent", "changed", "mse", "J", "right", "wrong"):
            close(stats[k], expected[k][:, :, 0, j].mean(axis=0))
        close(stats["swap_J"], expected["J"][:, 2:4, :, j].mean(axis=(0, 1)))
    ok = family(summary["main"], raw, ("switch", "track", "return_gain", "recovered"))
    practical = family(summary["controls"], raw, MODES[1:5] + WORLDS[:2])
    assert summary["primary"] == ok and summary["practical"] == (ok and practical)
    return ok, ok and practical


def audit(root, out):
    report = json.loads((out / "summary.json").read_text())
    eq(report["modes"], MODES)
    eq(report["worlds"], WORLDS)
    eq(report["periods"], PERIODS)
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
            print(panel, "128 lines, 12 worlds, 12 policies, 884736 steps, 10 contrasts verified")
    assert report["primary"] == all(x[0] for x in checks)
    assert report["practical"] == report["passed"] == all(x[1] for x in checks)


if __name__ == "__main__":
    if len(sys.argv) != 3 or not __debug__:
        raise SystemExit("python3 -B audit24.py LIFE_RESULTS RESULTS")
    audit(*map(Path, sys.argv[1:]))
