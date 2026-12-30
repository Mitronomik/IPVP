"""D-routing-25. Paired inference on D0 trajectories, with fixed acquisition cost."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import t as student


PANELS = dict(test=(251101, 1), confirm=(251201, 2))
MODES = "full threshold repeat current archive alternate nohistory forced hold seed1 seed2 seed3".split()
WORLDS = "stableA stableB memoryA memoryB sensorA sensorB physicalA physicalB MS_A MS_B SM_A SM_B".split()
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


def matched(d, s):
    # All pre-choice readings are coupled within each orientation. Do not compare
    # responses, actions or diagnoses after a potentially different second report.
    paths = ("cue", "sensor", "answer", "cause", "old", "fault", "loss", "check",
             "route", "action", "verdict", "J")
    for w in range(2, 12):
        stable = w % 2
        for key in ("alarm", "sigma", "loc", "cue", "base", "other"):
            eq(d[key][:, w], d[key][:, stable])
        for key in paths:
            eq(d[key][:, w, :s], d[key][:, stable, :s])
            if w >= 8:
                eq(d[key][:, w, :6], d[key][:, w-6, :6])
        eq(d["sensor"][:, w], d["sensor"][:, stable+2])
        for key in ("check", "pre"):
            eq(d[key][:, w, s], d[key][:, stable+2, s])
            same = d["sensor"][:, w, s] == d["sensor"][:, stable, s]
            eq(d[key][same, w, s], d[key][same, stable, s])
            if w >= 8:
                eq(d[key][:, w, 6], d[key][:, w-6, 6])


def validate(d, panel):
    base, s = PANELS[panel]
    eq(d["seeds"], [(seed, i) for seed in range(base, base+4) for i in range(32)])
    eq(d["modes"], MODES)
    eq(d["worlds"], WORLDS)
    eq(d["width"], 3+3*(d["seeds"][:, 1] % 2))
    shape = (128, 12, 8)
    for k, dim in dict(alarm=2, sigma=3, loc=0, cue=0, sensor=0, old=0, cause=0, fault=0,
                       base=0, other=0, answer=3, loss=9, check=12, route=12, action=12,
                       verdict=12, J=12, pre=4).items():
        a = d[k]
        assert a.shape == shape + ((dim,) if dim else ()) and np.isfinite(a).all(), k
    for k in ("cue", "sensor", "answer", "check", "base", "other"):
        assert d[k].dtype.kind in "iu" and np.isin(d[k], range(3)).all(), k
    assert (d["base"] != d["other"]).all()
    assert ((d["loc"] >= 0) & (d["loc"] < d["width"][:, None, None])).all()
    assert (d["loss"] >= 0).all()
    fault = np.zeros(shape, dtype=int)
    fault[:, :, s:5] = np.repeat([0, 1, 2, 3, 1, 2], 2)[None, :, None]
    fault[:, :, 6:] = np.repeat([0, 1, 2, 3, 2, 1], 2)[None, :, None]
    eq(d["fault"], fault)
    eq(d["old"], np.where(fault == 1, d["other"], d["base"]))
    eq(d["cause"], np.where((fault == 1) | (fault == 3), d["other"], d["base"]))
    q, rt, action = d["check"], d["route"], d["action"]
    assert np.isin(rt, range(4)).all() and np.isin(action, range(9)).all()
    assert (rt[..., 7] != 0).all()
    conflict = d["cue"] != d["sensor"]
    eq(q[..., 1], 2*conflict)
    for j, choice in ((2, 0), (3, 2), (4, 1), (8, 0)):
        eq(q[..., j], choice)
    eq(q[..., 5], np.broadcast_to(np.where(np.arange(8) % 2, 1, 2), shape))
    eq(rt[..., 8], 0)
    matched(d, s)
    observed = np.take_along_axis(d["answer"], q, axis=-1)
    label = np.select((rt == 1, rt == 2), (d["cue"][..., None], d["sensor"][..., None]), observed)
    proposal = np.where(label == 0, d["loc"][..., None] + 1, label + 6)
    prev = np.zeros_like(action)
    prev[:, :, 1:] = action[:, :, :-1]
    eq(action, np.where(rt == 0, prev, proposal))
    mse = np.take_along_axis(d["loss"], action, axis=-1)
    changed = action != prev
    np.testing.assert_allclose(d["J"], mse + 2*FEE + SWITCH*changed, atol=2e-15, rtol=0.)
    return conflict, changed, mse


def weighted(J, s):
    # One weight per step. Count each shared pre-reversal history only once.
    prefix = J[:, 2:8, s:6].mean(axis=1)
    suffix = J[:, 2:, 6:].mean(axis=1)
    return np.concatenate([prefix, suffix], axis=1).mean(axis=1)


def measure(d, panel):
    s = PANELS[panel][1]
    conflict, changed, mse = validate(d, panel)
    check = d["check"]
    F, G = conflict[:, 2:4, s], ~conflict[:, :2, s]
    U = (check[:, 2:4, s, 0] > 0).astype(int)
    V = (check[:, :2, s, 0] > 0).astype(int)
    a = d["action"]
    category = np.select((a == 0, a <= 6), (-1, 0), a-6)
    bad_class = category != d["cause"][..., None]
    bad_verdict = d["verdict"] != d["fault"][..., None]
    J = d["J"]
    return dict(seeds=d["seeds"], F=F, G=G, U=U, V=V, weighted=weighted(J, s),
                J=J.mean(axis=2), mse=mse.mean(axis=2), changed=changed.sum(axis=2),
                choices=np.stack([(check == k).sum(axis=2) for k in range(3)], axis=-1),
                bad_class=bad_class, bad_verdict=bad_verdict)


def comparisons(raw):
    loss = raw["weighted"]
    main = dict(response=(raw["F"] * raw["G"] * (raw["U"]-raw["V"])).mean(axis=1),
                majority=(raw["F"] * (raw["U"]-.5)).mean(axis=1),
                repeat=loss[:, 2]-loss[:, 0])
    extra = {MODES[m]: loss[:, m]-loss[:, 0] for m in (1, 3, 4, 5)}
    stable = {WORLDS[w]: raw["J"][:, w, 1]-raw["J"][:, w, 0] for w in range(2)}
    extra.update({k: x + MARGIN for k, x in stable.items()})
    return main, extra, stable


def analyze(d, panel):
    raw = measure(d, panel)
    main, controls, stable = comparisons(raw)
    ids = d["seeds"][:, 0]

    def tests(gains):
        return {key: paired(x, ids) for key, x in gains.items()}

    basic, practical = tests(main), tests(controls)
    ok, extra = adjust(basic), adjust(practical)
    scores = {}
    for j, key in enumerate(MODES):
        score = {k: raw[k][:, :, j].mean(axis=0).tolist() for k in ("changed", "mse", "J", "choices")}
        score["weighted"] = float(raw["weighted"][:, j].mean())
        scores[key] = score
    F, G, U, V = [raw[k] for k in "FGUV"]
    counts = dict(conflict=int(F.sum()), independent=int(U[F].sum()), pairs=int((F & G).sum()),
                  conflict_independent=int(U[F & G].sum()), agreement_independent=int(V[F & G].sum()))
    raw.update(main)
    raw.update(controls)
    return dict(primary=ok, practical=ok and extra, main=basic, controls=practical,
                counts=counts, policy=scores, without_margin=tests(stable)), raw


def run(root, out):
    if out.exists():
        raise FileExistsError(out)
    summary = dict(modes=MODES, worlds=WORLDS, margin=MARGIN, inputs={})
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
    print("D-routing-25", summary["primary"], summary["practical"])


if __name__ == "__main__":
    if len(sys.argv) != 3 or not __debug__:
        raise SystemExit("python3 -B route25.py LIFE_RESULTS NEW_RESULTS")
    run(*map(Path, sys.argv[1:]))
