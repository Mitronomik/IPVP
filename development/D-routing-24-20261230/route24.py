"""D-routing-24. Paired inference on D0 trajectories, with fixed acquisition cost."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import t as student


PANELS = dict(test=(241101, 10, 14, 30, 34, .90), confirm=(241201, 14, 18, 34, 37, .80))
MODES = "full alwaysA alwaysB alternate ema nohistory nofeedback free hold seed1 seed2 seed3".split()
WORLDS = [a + b for a in ("stable", "swap", "memory", "physical", "both", "joint") for b in "AB"]
PERIODS = "all from_s fault restored late_fault late_restored".split()
FEE, SWITCH = .0006, .00025
MARGIN = .0002
eq = np.testing.assert_array_equal


def paired(gain, series):
    x = np.asarray(gain, dtype=float)
    assert x.ndim == 1 and x.shape == series.shape and np.isfinite(x).all()
    assert len(np.unique(series)) == 4
    n = len(x)
    mean = float(x.mean())
    se = float(x.std(ddof=1) / np.sqrt(n)) if np.ptp(x) else 0.
    half = float(student.isf(.025, n - 1) * se)
    p = float(2 * student.sf(abs(mean) / se, n - 1)) if se else float(mean == 0.)
    return dict(mean=mean, low=mean-half, high=mean+half, p=p,
                series=[float(x[series == s].mean()) for s in np.unique(series)],
                positive=int((x > 0).sum()), negative=int((x < 0).sum()))


def adjust(entries):
    bound = 0.
    for i, row in enumerate(sorted(entries.values(), key=lambda r: r["p"])):
        bound = min(1., max(bound, (len(entries) - i) * row["p"]))
        row["holm"] = bound
        row["passed"] = bound <= .05 and row["low"] > 0 and sum(x > 0 for x in row["series"]) >= 3
    return all(r["passed"] for r in entries.values())


def check_twins(d):
    # Compare against each stable path up to AND including the first
    # purchase whose actual, observed message differs. Unbought data cannot count.
    prior = np.arange(48) < d["bounds"][:, :1]
    for w in range(2, 12):
        ref = w % 2
        for key in ("cause", "alarm", "sigma", "loc", "cue", "loss", "diag", "proposal",
                    "reliability", "route", "action", "J"):
            eq(d[key][:, w][prior], d[key][:, ref][prior])
        if w not in (2, 3, 8, 9):
            continue
        for key in ("cause", "alarm", "sigma", "loc", "cue", "loss"):
            eq(d[key][:, w], d[key][:, ref])
        base = d["route"][:, ref]
        different = d["diag"][:, w] != d["diag"][:, ref]
        evidence = (base >= 2) & np.take_along_axis(different, np.maximum(base, 2)-2, axis=-1)
        matched = ~np.logical_or.accumulate(evidence, axis=1)
        before = np.ones_like(matched)
        before[:, 1:] = matched[:, :-1]
        eq(d["route"][:, w][before], base[before])
        for key in ("action", "J"):
            eq(d[key][:, w][matched], d[key][:, ref][matched])


def validate(d, panel):
    base, lo, hi, left, right, good = PANELS[panel]
    eq(d["seeds"], [(s, i) for s in range(base, base+4) for i in range(32)])
    eq(d["modes"], MODES)
    eq(d["worlds"], WORLDS)
    assert d["width"].shape == (128,) and np.isin(d["width"], (3, 6)).all()
    assert d["bounds"].shape == (128, 2) and d["bounds"].dtype.kind in "iu"
    s, b = d["bounds"].T
    assert np.isin(s, range(lo, hi+1)).all() and np.isin(b, range(left, right+1)).all()
    shape = (128, 12, 48)
    for key, dim in dict(alarm=2, sigma=3, pred=3, loc=0, cue=0, cause=0, loss=9,
                         proposal=4, diag=2, reliability=3, route=12, action=12, J=12).items():
        a = d[key]
        assert a.shape == shape + ((dim,) if dim else ()) and np.isfinite(a).all(), key
    q, act, proposal = (d[k] for k in ("route", "action", "proposal"))
    assert all(d[k].dtype.kind in "iu" for k in ("route", "action", "proposal", "cause", "cue", "diag"))
    for key in ("cause", "diag"):
        assert np.isin(d[key], (0, 1, 2)).all()
    eq(d["cue"][:, :, 0], -1)
    assert np.isin(d["cue"][:, :, 1:], (0, 1, 2)).all()
    assert np.isin(proposal, (-1, 1, 2, 3, 4, 5, 6, 7, 8)).all()
    assert ((proposal <= d["width"][:, None, None, None]) | (proposal >= 7)).all()
    eq(proposal[..., 0], -1)
    eq(proposal[:, :, 0, 1], -1)
    assert np.isin(q, range(4)).all() and not (q[:, :, 0] == 1).any()
    assert (d["loss"] >= 0).all()
    t = np.arange(48)
    active = (t >= s[:, None]) & (t < b[:, None])
    for w in range(12):
        reliable = (w % 2) ^ (active & (w in (2, 3, 10, 11)))
        for channel in range(2):
            high = (channel == reliable) & ~(active & (w in (8, 9)))
            np.testing.assert_allclose(d["reliability"][:, w, :, channel+1],
                                       np.where(high, good, 1/3), rtol=0., atol=1e-7)
    paid = q >= 2
    assert (paid.sum(axis=2) <= 16).all()
    for j in range(len(MODES)):
        if j not in (7, 8):
            eq(paid[..., j], np.broadcast_to(t % 3 == 0, shape))
    eq(q[..., 8], 0)
    eq(q[:, :, ::3, 1], 2)
    eq(q[:, :, ::3, 2], 3)
    eq(q[:, :, ::3, 3], np.broadcast_to(2 + np.arange(16) % 2, shape[:2] + (16,)))
    ema = np.full(shape[:2] + (2,), .5)
    for i, tick in enumerate(range(0, 48, 3)):
        chosen = np.where(ema[..., 0] == ema[..., 1], i % 2, ema.argmax(axis=-1))
        eq(q[:, :, tick, 4], chosen + 2)
        agrees = d["diag"][:, :, tick] == d["cue"][:, :, tick+1, None]
        ema = np.where(chosen[..., None] == np.arange(2), (ema + agrees)*.5, ema)
    scores = d["pred"][:, :, ::3, 1:]
    selected = q[:, :, ::3, 0] - 2
    eq(np.take_along_axis(scores, selected[..., None], axis=-1)[..., 0], scores.max(axis=-1))
    old = np.zeros_like(act)
    old[:, :, 1:] = act[:, :, :-1]
    new = np.take_along_axis(proposal, q, axis=-1)
    eq(act, np.where(new < 0, old, new))
    changed = act != old
    mse = np.take_along_axis(d["loss"], act, axis=-1)
    np.testing.assert_allclose(d["J"], mse + FEE * paid + SWITCH * changed, atol=2e-15, rtol=0.)
    check_twins(d)
    return paid, changed, mse


def measure(d, paid, changed, mse):
    s, b = d["bounds"].T[:, :, None]
    t = np.arange(48)
    windows = (t >= 0*s, t >= s, (t >= s) & (t < b), t >= b, (t >= b-9) & (t < b), t >= 39+0*b)
    masks = np.stack(windows, axis=1)
    lengths = masks.sum(axis=-1)
    assert (lengths > 0).all()
    eq(masks[:, -2:, ::3].sum(axis=-1), 3)
    rel = d["reliability"][..., 1:]
    preferred = np.where(rel[..., 0] == rel[..., 1], -1, 2 + rel.argmax(axis=-1))
    correct = d["route"] == preferred[..., None]
    missed = paid & ~correct & (preferred[..., None] >= 0)
    data = dict(seeds=d["seeds"], bounds=d["bounds"], lengths=lengths)
    for key, arr in dict(spent=paid, changed=changed, mse=mse, J=d["J"],
                         A=d["route"] == 2, right=correct, wrong=missed).items():
        values = np.stack([(arr * m[:, None, :, None]).sum(axis=2) for m in windows], axis=2)
        data[key] = (values / lengths[:, None, :, None] if arr.dtype.kind == "f"
                     else values.astype(np.int16))
    # First three scheduled purchases of each period; same clocks for all worlds.
    ticks = ((d["bounds"] + 2) // 3)[..., None] * 3 + 3*np.arange(3)
    assert (ticks[:, 0, -1] < b[:, 0]).all() and (ticks < 48).all()
    i = np.arange(len(s))[:, None, None, None]
    w = np.arange(12)[None, :, None, None]
    data["ticks"] = ticks
    data["early"] = d["route"][i, w, ticks[:, None]]
    return data


def comparisons(raw):
    # Average within each line, never pool trajectories as independent samples.
    hit = raw["right"]
    x = hit[:, 2:4, 4, 0].sum(axis=1)
    c = raw["wrong"][:, :2, 4, 0].sum(axis=1)
    r = hit[:, 2:4, 5, 0].sum(axis=1)
    main = dict(switch=(x-c)/6, track=(x-3)/6, return_gain=(x+r-6)/6, recovered=(r-3)/6)
    J = raw["J"]
    swap = J[:, 2:4, 1].mean(axis=1)
    extra = {MODES[m]: swap[:, m]-swap[:, 0] for m in range(1, 5)}
    stable = {WORLDS[w]: J[:, w, 0, w+1]-J[:, w, 0, 0] for w in range(2)}
    extra.update({k: x + MARGIN for k, x in stable.items()})
    return dict(X=x/6, C=c/6, R=r/6), main, extra, stable


def analyze(d, panel):
    raw = measure(d, *validate(d, panel))
    rates, main, controls, stable = comparisons(raw)
    ids = d["seeds"][:, 0]
    def tests(gains):
        return {key: paired(x, ids) for key, x in gains.items()}

    basic, practical = tests(main), tests(controls)
    ok, extra = adjust(basic), adjust(practical)
    scores = {}
    for j, key in enumerate(MODES):
        score = {k: raw[k][:, :, 0, j].mean(axis=0).tolist()
                 for k in ("spent", "changed", "mse", "J", "right", "wrong")}
        score["swap_J"] = raw["J"][:, 2:4, :, j].mean(axis=(0, 1)).tolist()
        scores[key] = score
    for group in (rates, main, controls):
        raw.update(group)
    return dict(primary=ok, practical=ok and extra, main=basic, controls=practical,
                share={k: float(x.mean()) for k, x in rates.items()}, policy=scores,
                without_margin=tests(stable)), raw


def run(root, out):
    if out.exists():
        raise FileExistsError(out)
    summary = dict(modes=MODES, worlds=WORLDS, periods=PERIODS, margin=MARGIN, inputs={})
    packed = {}
    for panel in PANELS:
        path = root / (panel + ".npz")
        summary["inputs"][path.name] = sha256(path.read_bytes()).hexdigest()
        with np.load(path, allow_pickle=False) as archive:
            summary[panel], values = analyze(dict(archive), panel)
        packed.update({panel + "_" + k: x for k, x in values.items()})
    for key in ("primary", "practical"):
        summary[key] = all(summary[panel][key] for panel in PANELS)
    summary["passed"] = summary["practical"]
    out.mkdir()
    np.savez_compressed(out / "paired.npz", **packed)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print("D-routing-24", summary["primary"], summary["practical"])


if __name__ == "__main__":
    if len(sys.argv) != 3 or not __debug__:
        raise SystemExit("python3 -B route24.py LIFE_RESULTS NEW_RESULTS")
    run(*map(Path, sys.argv[1:]))
