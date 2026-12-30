"""Retention of correct diagnoses on matched Life-H26 histories."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
from scipy.stats import t


PANELS = ("test", "confirm")
MODES = "full threshold repeat current archive alternate nohistory forced hold seed1 seed2 seed3 closed h25".split()
PAIRS = ((1, 2), (1, 3), (2, 3))
PRIMARY = ("diagnosis_closed", "diagnosis_h25", "action_closed", "action_h25")
PRACTICAL = ("vs_closed", "vs_h25", "vs_current", "vs_archive", "vs_alternate")


def paired(values, series):
    x = np.asarray(values, dtype=float)
    assert x.shape == series.shape and x.ndim == 1 and np.isfinite(x).all()
    m = float(x.mean())
    se = float(x.std(ddof=1) / np.sqrt(len(x))) if np.ptp(x) else 0.
    width = float(t.isf(.025, len(x)-1) * se)
    p = float(2*t.sf(abs(m)/se, len(x)-1)) if se else float(m == 0)
    return dict(mean=m, low=m-width, high=m+width, p=p, lines=len(x),
                series=[float(x[series == g].mean()) for g in np.unique(series)],
                positive=int(np.sum(x > 0)), negative=int(np.sum(x < 0)))


def family(lines, keys, series):
    rows = {k: paired(lines[k], series) for k in keys}
    adjusted = 0.
    for i, row in enumerate(sorted(rows.values(), key=lambda r: r["p"])):
        adjusted = min(1., max(adjusted, (len(rows)-i) * row["p"]))
        row.update(holm=adjusted, passed=bool(adjusted <= .05 and row["low"] > 0
                                            and sum(x > 0 for x in row["series"]) >= 3))
    return rows, all(r["passed"] for r in rows.values())


def same(a, b):
    np.testing.assert_allclose(a, b, atol=1e-10, rtol=0)


def shared_prefix(d, left, right, t):
    """No separation before the second observation under identical histories."""
    a, b = slice(left*2, left*2+2), slice(right*2, right*2+2)
    for k in ("cue", "sensor", "alarm", "sigma", "loc", "check", "pre"):
        same(d[k][:, a, :t+1], d[k][:, b, :t+1])
    for k in ("answer", "cause", "old", "fault", "route", "action", "J", "post", "verdict"):
        same(d[k][:, a, :t], d[k][:, b, :t])
    q = d["check"][:, a, t, 0]
    def measured(section):
        return np.take_along_axis(d["answer"][:, section, t], q[..., None], axis=-1)[..., 0]
    equal = measured(a) == measured(b)
    same(d["post"][:, a, t][equal], d["post"][:, b, t][equal])
    same(d["verdict"][:, a, t, 0][equal], d["verdict"][:, b, t, 0][equal])
    return equal


def margin(probs, i, j):
    """Signed score difference in the two matched worlds, preserving orientations."""
    def score(world):
        p = probs[:, 2*world:2*world+2]
        return p[..., i] - p[..., j]
    return (score(i) - score(j))/2


def joint(verdict):
    """Line × first fault × orientation × stage (4..7) × policy."""
    rows = []
    for first in (1, 2):
        stay = verdict[:, 2*first:2*first+2, 4:8]
        turn = verdict[:, 2*first+6:2*first+8, 4:8]
        stay_ok = stay == np.array([first, 0, first, first])[:, None]
        turn_ok = turn == np.array([first, 0, 3-first, 3-first])[:, None]
        rows.append(stay_ok & turn_ok)
    return np.stack(rows, axis=1)


def episode_scores(hit, correct, s):
    """Score only the first eligible hit and all later diagnoses. Never restart."""
    first, retained = [], []
    for world, start, end in [(1, s, 4), (3, s, 4), (1, 6, 7), (3, 6, 7), (5, 6, 7)]:
        w = slice(2*world, 2*world+2)
        eligible = hit[:, w, start:end]
        found = eligible.any(2)
        tick = np.where(found, eligible.argmax(2)+start, -1)
        later = np.arange(start+1, end+1)[:, None] > tick[:, :, None]
        kept = found & (correct[:, w, start+1:end+1] | ~later).all(2)
        first.append(tick)
        retained.append(kept)
    return np.stack(first, 1), np.stack(retained, 1)


def metrics(d, s):
    paired = [shared_prefix(d, i, j, s) for i, j in PAIRS]
    reverse = [shared_prefix(d, i, i+3, 6) for i in (1, 2)]
    out = dict(seeds=d["seeds"], same_onset=np.stack(paired, 1),
               same_return=np.stack(reverse, 1), stages=joint(d["verdict"]))
    for head in ("pre", "post"):
        out[head] = np.stack([margin(d[head], i, j) for i, j in PAIRS], axis=1)
    correct = d["verdict"] == d["fault"][..., None]
    target = np.where(d["cause"] == 0, d["target"]+1, d["cause"]+6)
    exact = d["action"] == target[..., None]
    for name, hit in (("diagnosis", correct), ("action", exact)):
        first, kept = episode_scores(hit, correct, s)
        out["first_"+name], out["kept_"+name] = first, kept
        scores = kept.mean(axis=(1, 2))
        for mode in ("closed", "h25"):
            out[name+"_"+mode] = scores[:, 0]-scores[:, MODES.index(mode)]
    out["recall"] = (d["verdict"][:, 2:8, 4, 0].reshape(-1, 3, 2)
                     == np.arange(1, 4)[:, None])
    out["success"] = out["stages"].all(axis=3)
    freq = out["success"].mean(axis=(1, 2))
    for name in PRACTICAL:
        out[name] = freq[:, 0] - freq[:, MODES.index(name[3:])]
    return out


def evaluate(z):
    series = z["seeds"][:, 0]
    tests, p = family(z, PRIMARY, series)
    checks, q = family(z, PRACTICAL, series)
    recall = z["recall"].mean((0, 2))
    joint_full = z["success"][..., 0].sum(0)
    primary = p and bool(np.all(recall[[0, 2]] > 1/3))
    practical = primary and q and bool(np.all(joint_full > 0))
    return dict(primary=primary, practical=practical, tests=tests, checks=checks,
                recall=recall.tolist(), joint_full=joint_full.tolist(),
                retained={name: z['kept_'+name].mean((0, 1, 2)).tolist() for name in ('diagnosis', 'action')},
                joint={m: float(z["success"][..., i].mean()) for i, m in enumerate(MODES)
                       if m != "hold"})


def read(path, panel):
    with np.load(path, allow_pickle=False) as raw:
        d = {k: raw[k] for k in ("seeds", "check", "route", "action", "J", "verdict", "cue",
                                "sensor", "answer", "cause", "old", "fault", "alarm", "sigma",
                                "loc", "pre", "post", "target", "offers", "missing")}
        assert list(raw["modes"]) == MODES
    base = 261101 if panel == "test" else 261201
    expected = {(seed, i) for seed in range(base, base+4) for i in range(32)}
    assert d["seeds"].shape == (128, 2) and set(map(tuple, d["seeds"])) == expected
    assert all(np.isfinite(v).all() for v in d.values())
    assert d["verdict"].shape == (128, 12, 8, 14)
    options = np.concatenate((d["offers"], d["missing"][..., None]), axis=-1)
    assert np.all(np.sort(options, axis=-1) == np.arange(3))
    assert np.all(options == options[:, :1])
    assert np.all(d["check"][..., MODES.index("closed")] != d["missing"])
    for k in ("pre", "post"):
        assert d[k].shape == (128, 12, 8, 4) and (d[k] >= 0).all()
        same(d[k].sum(3), 1)
    same(d["post"].argmax(3), d["verdict"][..., 0])
    s = 1 if panel == "test" else 2
    fault = np.zeros((12, 8), int)
    fault[:, s:5] = np.repeat([0, 1, 2, 3, 1, 2], 2)[:, None]
    fault[:, 6:] = np.repeat([0, 1, 2, 3, 2, 1], 2)[:, None]
    assert np.all(d["fault"] == fault)
    return d, s


def main(src, dst):
    dst.mkdir(parents=True, exist_ok=False)
    report = {}
    for panel in PANELS:
        path = src / (panel + ".npz")
        z = metrics(*read(path, panel))
        np.savez_compressed(dst/path.name, **z)
        row = report[panel] = evaluate(z)
        row["input_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        print(panel, json.dumps(row, sort_keys=True, allow_nan=False))
    for k in ("primary", "practical"):
        report[k] = all(report[p][k] for p in PANELS)
    report["passed"] = report["practical"]
    (dst / "summary.json").write_text(json.dumps(report, indent=2, sort_keys=True,
                                                  allow_nan=False)+"\n", encoding="utf-8")
    print("D-temporal-26", {k: report[k] for k in ("primary", "practical", "passed")})


if __name__ == "__main__":
    if len(sys.argv) != 3 or not __debug__:
        raise SystemExit("python3 -B time26.py LIFE_RESULTS NEW_RESULTS")
    main(*map(Path, sys.argv[1:]))
