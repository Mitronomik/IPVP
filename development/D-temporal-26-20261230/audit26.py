"""Independent D-temporal-26 verifier. Does not import the primary analysis."""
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


MODES = "full threshold repeat current archive alternate nohistory forced hold seed1 seed2 seed3 closed h25".split()


def decide(z, checksum):
    main, p_ok = tests(z, ["diagnosis_closed", "diagnosis_h25", "action_closed", "action_h25"])
    practice, b_ok = tests(z, ["vs_closed", "vs_h25", "vs_current", "vs_archive", "vs_alternate"])
    recalled = z["recall"].sum((0, 2)) / (2*len(z["seeds"]))
    counts = z["success"][:, :, :, 0].sum(0)
    primary = bool(p_ok and np.min(recalled[[0, 2]]) > 1/3)
    practical = bool(primary and b_ok and np.min(counts) >= 1)
    rates = {m: z["success"][..., j].mean() for j, m in enumerate(MODES) if m != "hold"}
    return dict(primary=primary, practical=practical, tests=main, checks=practice, joint=rates,
                retained={label: z["kept_"+label].sum((0, 1, 2))/(10*len(z["seeds"]))
                          for label in ["diagnosis", "action"]},
                recall=recalled, joint_full=counts, input_sha256=checksum)


def replay(d, s):
    """Check acquisition arms, correction paths and charges in all worlds."""
    n = len(d["seeds"])
    active = np.zeros((n, 12, len(MODES)), dtype=int)
    row = np.arange(n)[:, None, None]
    world = np.arange(12)[None, :, None]
    for t in range(8):
        fault = [0]*6 if t < s or t == 5 else ([0, 1, 2, 3, 1, 2] if t < 5 else [0, 1, 2, 3, 2, 1])
        f = np.tile(np.repeat(fault, 2), (n, 1))
        compare(d["fault"][:, :, t], f)
        base, other = (d[k][:, :, t] for k in ("base", "other"))
        assert (base != other).all()
        compare(d["old"][:, :, t], np.where(f == 1, other, base))
        compare(d["cause"][:, :, t], np.where((f == 1) | (f == 3), other, base))
        q = d["check"][:, :, t]
        m, x = (d[k][:, :, t] for k in ("cue", "sensor"))
        compare(q[:, :, 1], (m != x)*2)
        assert np.all(q[:, :, 2:6] == [0, 2, 1, 1 if t % 2 else 2])
        y = d["answer"][row, world, t, q]
        r = d["route"][:, :, t]
        assert np.isin(r, np.arange(4)).all()
        label = np.where(r == 1, m[..., None], np.where(r == 2, x[..., None], y))
        target = np.where(label == 0, d["loc"][:, :, t, None]+1, label+6)
        chosen = np.where(r == 0, active, target)
        mse = d["loss"][row, world, t, chosen]
        compare(d["action"][:, :, t], chosen)
        compare(d["J"][:, :, t], mse + .0012 + (active != chosen)*.00025)
        active = chosen
    compare(d["verdict"][..., 0], np.argmax(d["post"], axis=-1))
    compare(d["fork_verdict"], d["fork_post"].argmax(-1))
    q = d["scores"].argmin(-1)
    compare(d["check"][..., 0], q)
    compare(np.take_along_axis(d["fork_post"], q[..., None, None], 3)[..., 0, :], d["post"])
    compare(np.take_along_axis(d["fork_J"], q[..., None], 3)[..., 0], d["J"][..., 0])
    assert np.all(d["check"][..., 12] != d["missing"])
    for k in (0, 1, 2):
        assert np.all(((d["offers"] == k).sum(3)+(d["missing"] == k)) == 1)


def rebuild(d, s):
    n = len(d["seeds"])
    verdict = d["verdict"]
    data = dict(seeds=d["seeds"], pre=np.empty((n, 3, 2, 8)), post=np.empty((n, 3, 2, 8)),
                same_onset=np.empty((n, 3, 2), bool), same_return=np.empty((n, 2, 2), bool),
                stages=np.empty((n, 2, 2, 4, len(MODES)), bool), recall=np.empty((n, 3, 2), bool))
    for k in range(n):
        for j in (0, 1):
            for ix, (left, right, tick) in enumerate([(2, 4, s), (2, 6, s), (4, 6, s), (2, 8, 6), (4, 10, 6)]):
                a, b = left+j, right+j
                for field in ("cue", "sensor", "alarm", "sigma", "loc", "check", "pre"):
                    x = d[field][k, a, :tick+1]
                    y = d[field][k, b, :tick+1]
                    assert np.max(abs(x-y)) < 1e-10
                for field in ("route", "action", "J", "answer", "verdict", "post"):
                    assert np.max(abs(d[field][k, a, :tick]-d[field][k, b, :tick])) < 1e-10
                q = d["check"][k, a, tick, 0]
                same = d["answer"][k, a, tick, q] == d["answer"][k, b, tick, q]
                if same:
                    assert np.max(abs(d["post"][k, a, tick]-d["post"][k, b, tick])) < 1e-10
                if ix < 3:
                    data["same_onset"][k, ix, j] = same
                    for head in ("pre", "post"):
                        x = d[head][k, a]-d[head][k, b]
                        data[head][k, ix, j] = (x[:, left//2]-x[:, right//2])*.5
                    data["recall"][k, ix, j] = verdict[k, 2*(ix+1)+j, 4, 0] == ix+1
                else:
                    data["same_return"][k, ix-3, j] = same
                    for t in range(4, 8):
                        match = (verdict[k, a, t] == d["fault"][k, a, t]) & (
                            verdict[k, b, t] == d["fault"][k, b, t])
                        data["stages"][k, ix-3, j, t-4] = match
    data["success"] = data["stages"].sum(axis=3) == 4
    for label in ["diagnosis", "action"]:
        first = np.full((n, 5, 2, len(MODES)), -1, int)
        kept = np.zeros(first.shape, bool)
        episodes = [(2, s, 4), (6, s, 4), (2, 6, 7), (6, 6, 7), (10, 6, 7)]
        for idx, (world, start, end) in enumerate(episodes):
            for j in (0, 1):
                w = world+j
                for i in range(n):
                    for mode in range(len(MODES)):
                        for t in range(start, end):
                            if label == "action":
                                c = d["cause"][i, w, t]
                                goal = (d["target"][i, w, t]+1, 7, 8)[c]
                                hit = d["action"][i, w, t, mode] == goal
                            else:
                                hit = verdict[i, w, t, mode] == d["fault"][i, w, t]
                            if hit:
                                first[i, idx, j, mode] = t
                                kept[i, idx, j, mode] = all(
                                    verdict[i, w, u, mode] == d["fault"][i, w, u]
                                    for u in range(t+1, end+1))
                                break
        data["first_"+label] = first
        data["kept_"+label] = kept
        avg = kept.sum((1, 2))/10
        for mode in [12, 13]:
            data[label+"_"+MODES[mode]] = avg[:, 0]-avg[:, mode]
    for i in (12, 13, 3, 4, 5):
        x = data["success"].astype(float)
        data["vs_"+MODES[i]] = (x[..., 0]-x[..., i]).mean((1, 2))
    return data


def audit(life, results):
    summary = json.loads((results / "summary.json").read_text())
    for s, panel in enumerate(("test", "confirm"), 1):
        path = life / (panel + ".npz")
        with np.load(path, allow_pickle=False) as raw, np.load(results/path.name, allow_pickle=False) as own:
            d = dict(raw)
            assert list(d["modes"]) == MODES and len(d["seeds"]) == 128
            replay(d, s)
            data = rebuild(d, s)
            compare(dict(own), data)
            compare(summary[panel], decide(data, hashlib.sha256(path.read_bytes()).hexdigest()))
            print(panel, len(data), "arrays, 128 lines, 12 worlds, paths, pre/post, 4+5 tests verified")
    for key in ["primary", "practical"]:
        assert summary[key] == all(summary[p][key] for p in ["test", "confirm"])
    assert summary["passed"] == summary["practical"]
    print("Verified. Primary", summary["primary"], "practical", summary["practical"])


if __name__ == "__main__":
    if len(sys.argv) != 3 or not __debug__:
        raise SystemExit("python3 -B audit26.py LIFE_RESULTS RESULTS")
    audit(*map(Path, sys.argv[1:]))
