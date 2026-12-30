"""Independent D-temporal-24 verifier. Does not import the primary analysis."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
from scipy import stats


def compare(saved, expected):
    if isinstance(expected, dict):
        assert saved.keys() == expected.keys(), (saved.keys(), expected.keys())
        for key in expected:
            compare(saved[key], expected[key])
    elif np.asarray(expected).dtype.kind == "f":
        np.testing.assert_allclose(saved, expected, rtol=2e-10, atol=3e-15)
    else:
        np.testing.assert_array_equal(saved, expected)


def sample(x, seeds):
    if np.ptp(x) == 0:
        low = high = x[0]
        p = float(x[0] == 0.)
    else:
        res = stats.ttest_1samp(x, 0)
        low, high = res.confidence_interval()
        p = res.pvalue
    series = np.array([x[seeds == seed].mean() for seed in np.unique(seeds)])
    return dict(mean=x.mean(), series=series, low=low, high=high, p=p, lines=len(x),
                positive=(x > 0).sum(), negative=(x < 0).sum())


def tests(data, fields):
    rows = {k: sample(data[k], data["seeds"][:, 0]) for k in fields}
    p = np.array([r["p"] for r in rows.values()])
    order = np.argsort(p)
    corrected = np.maximum.accumulate(np.sort(p) * np.arange(len(fields), 0, -1)).clip(0, 1)
    for row, adj in zip(rows.values(), corrected[np.argsort(order)]):
        row.update(holm=adj, passed=bool(row["low"] > 0 and adj <= .05
                                        and np.sum(row["series"] > 0) >= 3))
    return rows, all(r["passed"] for r in rows.values())


def decide(z, checksum):
    main, p_ok = tests(z, ["physical_exchange", "sensor_localization", "memory_localization"])
    behavior, b_ok = tests(z, ["sensor_reversed", "memory_down", "sensor_upper", "sensor_lower",
                                "memory_upper", "memory_lower"])
    drops = {k: z[k].mean() for k in ["sensor_drop_early", "memory_drop"]}
    late = z["sensor_late"]
    best = dict(stable=late[:, :2].mean(0), swap=(1.-late[:, 2:4]).mean(0))
    primary = bool(p_ok and all(x > 0 for x in drops.values()))
    practical = bool(primary and b_ok and np.min(list(best.values())) > .5)
    remainders = {k: sample(z[k+"_residual"], z["seeds"][:, 0]) for k in ["memory", "sensor"]}
    return dict(primary=primary, practical=practical, tests=main, checks=behavior,
                raw_drops=drops, best_late=best, residuals=remainders, input_sha256=checksum)


def replay(d):
    """Check all executed corrections and costs from policy proposals and D0 losses."""
    n = len(d["seeds"])
    active = np.zeros((n, 12, 12), dtype=int)
    row = np.arange(n)[:, None, None]
    world = np.arange(12)[None, :, None]
    full_mse = np.empty((n, 12, 48))
    assert np.isin(d["route"], [0, 1, 2, 3]).all()
    for t in range(48):
        r = d["route"][:, :, t]
        candidate = d["proposal"][row, world, t, r]
        chosen = np.where(candidate < 0, active, candidate)
        mse = d["loss"][row, world, t, chosen]
        compare(d["action"][:, :, t], chosen)
        compare(d["J"][:, :, t], mse + (r >= 2)*.0006 + (active != chosen)*.00025)
        full_mse[:, :, t] = mse[..., 0]
        active = chosen
    return full_mse


def streak(indicators, start, stop):
    """First and first consecutive success, timestamped by the latter observation."""
    single = double = -1
    prev = False
    if start >= 0:
        for tick, success in indicators:
            if start <= tick < stop:
                if success and single < 0:
                    single = tick
                if success and prev:
                    double = tick
                    break
                prev = success
    return single, double


def rebuild(d, mse):
    r, a = d["route"][..., 0], d["action"][..., 0]
    p, e = d["pred"], d["loss"]
    n = len(d["seeds"])
    z = dict(seeds=d["seeds"], bounds=d["bounds"], first=np.full((n, 12), -1),
             mem_drop=np.zeros((n, 12, 48)), sensor_drop=np.zeros((n, 12, 48)),
             price=np.zeros((n, 2, 48)))
    for i, (s, b) in enumerate(d["bounds"]):
        for j in range(2):
            for w in range(j, 12, 2):
                for tick in range(b):
                    if d["cue"][i, j, tick] != d["cue"][i, w, tick]:
                        z["first"][i, w] = tick
                        break
                    if tick:
                        t = tick-1
                        route = r[i, j, t]
                        if (mse[i, j, t] != mse[i, w, t] or (route >= 2 and
                                d["diag"][i, j, t, route-2] != d["diag"][i, w, t, route-2])):
                            z["first"][i, w] = tick
                            break
                    assert r[i, j, tick] == r[i, w, tick]
                    assert np.max(abs(p[i, j, tick] - p[i, w, tick])) < 1e-10
                    assert abs(d["pred_change"][i, j, tick]-d["pred_change"][i, w, tick]) < 1e-10
                assert z["first"][i, w] < 0 or z["first"][i, w] >= s
                delta = p[i, j]-p[i, w]
                z["mem_drop"][i, w] = delta[:, 0]
                z["sensor_drop"][i, w] = .5*(delta[:, 1+j] - delta[:, 2-j])
                for name, end in [("late", b), ("reset", 48)]:
                    choices = r[i, w, end-9:end]
                    assert np.count_nonzero(choices >= 2) == 3
                    for family, value, denom in [("memory", 1, 6), ("sensor", 2+j, 3)]:
                        key = family+"_"+name
                        if key not in z:
                            z[key] = np.zeros((n, 12))
                        z[key][i, w] = np.count_nonzero(choices == value) / denom
            for t in range(48):
                x, y = a[i, j, t], a[i, j+6, t]
                swapped = (e[i, j+6, t, x] - e[i, j+6, t, y]) + (e[i, j, t, y] - e[i, j, t, x])
                z["price"][i, j, t] = swapped / 2
            old = j+2
            paid = list(range(0, 48, 3))
            timelines = [
                ("swap", j+2, [(t, r[i, j, t] == old and r[i, j+2, t] != old) for t in paid]),
                ("reset", j+2, [(t, r[i, j, t] == old and r[i, j+2, t] == old) for t in paid]),
                ("memory", j+4, [(t, r[i, j, t] == 1 and r[i, j+4, t] != 1)
                                 for t in range(48) if t % 3]),
                ("physical", j+6, list(enumerate(z["price"][i, j] > 0))),
            ]
            for name, w, timeline in timelines:
                clocks = [("boundary", s, b), ("available", z["first"][i, w], b)]
                if name == "reset":
                    clocks = [("boundary", b, 48)]
                for clock, start, stop in clocks:
                    for label, when in zip(["once", "twice"], streak(timeline, start, stop)):
                        key = "_".join([name, clock, label])
                        if key not in z:
                            z[key] = np.full((n, 2), -1)
                        z[key][i, j] = when

    for key, raw, target, off1, off2, effect in [
        ("memory", "mem_drop", 4, 2, 6, "memory_down"),
        ("sensor", "sensor_drop", 2, 4, 6, "sensor_reversed"),
    ]:
        avg = np.stack([z[raw][i, :, s:s+9].mean(1) for i, (s, _) in enumerate(z["bounds"])])
        focus = avg[:, target:target+2].mean(1)
        z["memory_drop" if key == "memory" else "sensor_drop_early"] = focus
        z[key+"_localization"] = focus - avg[:, [off1, off1+1, off2, off2+1]].mean(1)
        for period, out in (("late", effect), ("reset", key+"_residual")):
            freq = z[key+"_"+period]
            z[out] = (freq[:, :2] - freq[:, target:target+2]).mean(1)
        z[key+"_upper"] = .1 - z[key+"_residual"]
        z[key+"_lower"] = .1 + z[key+"_residual"]
    z["physical_exchange"] = np.array([z["price"][i, :, s:s+3].mean()
                                        for i, (s, _) in enumerate(z["bounds"])])
    return z


def audit(life, results):
    saved = json.loads((results / "summary.json").read_text())
    for panel in ("test", "confirm"):
        path = life / (panel + ".npz")
        with np.load(path, allow_pickle=False) as data, np.load(results/path.name, allow_pickle=False) as own:
            d = dict(data)
            assert d["seeds"].shape == (128, 2)
            assert (d["alarm"] == d["alarm"][:, :1]).all()
            z = rebuild(d, replay(d))
            compare(dict(own), z)
            compare(saved[panel], decide(z, hashlib.sha256(path.read_bytes()).hexdigest()))
            print(panel, len(z), "arrays, 128 lines, 12 worlds, 12 policy paths,",
                  "3+6 tests, onset clocks and decisions verified")
    for key in ["primary", "practical"]:
        assert saved[key] == all(saved[p][key] for p in ["test", "confirm"])
    assert saved["passed"] == saved["practical"]
    print("Verified. Primary", saved["primary"], "practical", saved["practical"])


if __name__ == "__main__":
    if len(sys.argv) != 3 or not __debug__:
        raise SystemExit("python3 -B audit24.py LIFE_RESULTS RESULTS")
    audit(*map(Path, sys.argv[1:]))
