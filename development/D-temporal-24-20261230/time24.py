"""D-temporal-24. Paired, pre-specified analysis of frozen Life-H24 outputs."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
from scipy.stats import t


SCENARIOS = ("stable", "swap", "memory", "physical", "both", "joint")
PANELS = ("test", "confirm")
MODES = ("full", "alwaysA", "alwaysB", "alternate", "ema", "nohistory", "nofeedback",
         "free", "hold", "seed1", "seed2", "seed3")
TICKS = np.arange(48)
PAIR = np.arange(12) % 2
OLD = 2 + PAIR[:, None]
PAID = TICKS % 3 == 0
PRIMARY = ("memory_localization", "sensor_localization", "physical_exchange")
PRACTICAL = ("memory_down", "sensor_reversed", "memory_lower", "memory_upper",
             "sensor_lower", "sensor_upper")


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


def first_available(d):
    """First possible input divergence, not first intervention or alarm."""
    route = d["route"][..., 0]
    response = np.where(route < 2, -1,
                        np.where(route == 2, d["diag"][..., 0], d["diag"][..., 1]))
    current = (d["cue"] != d["cue"][:, PAIR])
    current |= (d["alarm"] != d["alarm"][:, PAIR]).any(-1)
    # First divergence of feedback J has the same timing as that of MSE
    # because prior routes and actions are equal before any input divergence.
    feedback = d["J"][..., 0]
    previous = (response != response[:, PAIR]) | (feedback != feedback[:, PAIR])
    current[..., 1:] |= previous[..., :-1]
    s, b = d["bounds"].T
    first = np.where(current, TICKS, 48).min(2)
    assert np.all(first >= s[:, None])
    shared = TICKS < first[..., None]
    for x in (route, d["pred_change"], *d["pred"].transpose(3, 0, 1, 2)):
        assert np.allclose(x[shared], x[:, PAIR][shared], rtol=0, atol=1e-10)
    # A paid message may already change the applied correction on its own tick.
    same_action = shared & (response == response[:, PAIR])
    action = d["action"][..., 0]
    assert np.array_equal(action[same_action], action[:, PAIR][same_action])
    return np.where(first < b[:, None], first, -1)


def exchange(loss, action):
    """Symmetric MSE difference for physical versus stable (directions A, B)."""
    def mse(w, other):
        return np.take_along_axis(loss[:, w], action[:, other, :, None], axis=-1)[..., 0]
    stable, physical = slice(2), slice(6, 8)
    return ((mse(physical, stable) - mse(physical, physical))
            + (mse(stable, physical) - mse(stable, stable))) / 2


def window(x, start, duration=9, schedule=None):
    """Within-line, within-orientation average over a calendar window."""
    mask = (TICKS >= start[:, None]) & (TICKS < start[:, None]+duration)
    if schedule is not None:
        mask &= schedule
    assert (mask.sum(-1) == mask[0].sum()).all() and mask[0].any()
    return np.sum(x * mask[:, None], axis=-1) / mask[0].sum()


def metrics(d):
    s, b = d["bounds"].T
    route = d["route"][..., 0]
    old = route == OLD
    memory, pa, pb = d["pred"].transpose(3, 0, 1, 2)
    adv = (pa - pb) * np.where(OLD == 2, 1, -1)
    mem_drop = memory[:, PAIR] - memory
    sensor_drop = (adv[:, PAIR] - adv) / 2
    price = exchange(d["loss"], d["action"][..., 0])
    out = dict(seeds=d["seeds"], bounds=d["bounds"], first=first_available(d),
               mem_drop=mem_drop, sensor_drop=sensor_drop, price=price)
    m, q = (window(x, s).reshape(len(s), 6, 2).mean(-1) for x in (mem_drop, sensor_drop))
    out["memory_drop"] = m[:, 2]
    out["sensor_drop_early"] = q[:, 1]
    out["memory_localization"] = m[:, 2] - (m[:, 1] + m[:, 3])/2
    out["sensor_localization"] = q[:, 1] - (q[:, 2] + q[:, 3])/2
    out["physical_exchange"] = window(price, s, 3).mean(-1)
    for name, indicator, schedule, j in (("memory", route == 1, ~PAID, 4), ("sensor", old, PAID, 2)):
        early = window(indicator, b-9, schedule=schedule)
        reset = window(indicator, np.full(len(b), 39), schedule=schedule)
        out[name+"_late"] = early
        out[name+"_reset"] = reset
        diff = (early[:, :2] - early[:, j:j+2]).mean(-1)
        out["memory_down" if j == 4 else "sensor_reversed"] = diff
        delta = (reset[:, :2] - reset[:, j:j+2]).mean(-1)
        out[name+"_residual"] = delta
        out[name+"_lower"] = .1 + delta
        out[name+"_upper"] = .1 - delta
    return out


def evaluate(z):
    series = z["seeds"][:, 0]
    tests, ok = family(z, PRIMARY, series)
    checks, usable = family(z, PRACTICAL, series)
    raw = {k: float(z[k].mean()) for k in ("memory_drop", "sensor_drop_early")}
    stable = z["sensor_late"][:, :2].mean(0)
    swap = 1 - z["sensor_late"][:, 2:4].mean(0)
    primary = ok and min(raw.values()) > 0
    practical = primary and usable and bool(min(*stable, *swap) > .5)
    return dict(primary=primary, practical=practical, tests=tests, checks=checks,
                raw_drops=raw, best_late=dict(stable=stable.tolist(), swap=swap.tolist()),
                residuals={k: paired(z[k+"_residual"], series) for k in ("memory", "sensor")})


def reaction_times(d, z):
    """Times are absolute zero-based. Consecutive hits register on the second."""
    r = d["route"][..., 0]
    old = r == OLD
    events = {
        "swap": (old[:, :2] & ~old[:, 2:4], PAID, 2),
        "memory": ((r[:, :2] == 1) & (r[:, 4:6] != 1), ~PAID, 4),
        "physical": (z["price"] > 0, np.ones(48, bool), 6),
        "reset": (old[:, :2] & old[:, 2:4], PAID, 2),
    }
    s, b = d["bounds"].T
    out = {}
    for name, (event, eligible, world) in events.items():
        anchor = z["first"][:, world:world+2]
        stop = (np.full_like(b, 48) if name == "reset" else b)[:, None]
        clocks = {"boundary": (b if name == "reset" else s)[:, None]}
        if name != "reset":
            clocks["available"] = anchor
        when = TICKS[eligible]
        for clock, start in clocks.items():
            first = (when >= start[..., None]) & (when < stop[..., None]) & (start[..., None] >= 0)
            hit = first & event[..., eligible]
            twice = hit.copy()
            twice[..., 0] = False
            twice[..., 1:] &= hit[..., :-1]
            for label, marks in (("once", hit), ("twice", twice)):
                out[f"{name}_{clock}_{label}"] = np.where(marks.any(-1), when[marks.argmax(-1)], -1)
    return out


def read(path, panel):
    with np.load(path, allow_pickle=False) as data:
        d = {k: data[k] for k in ("seeds", "bounds", "cue", "cause", "diag", "alarm", "route",
                                 "action", "loss", "J", "pred", "pred_change")}
        if "modes" in data:
            assert tuple(data["modes"]) == MODES
    series, counts = np.unique(d["seeds"][:, 0], return_counts=True)
    lo = 241101 if panel == "test" else 241201
    assert np.array_equal(series, np.arange(lo, lo+4)) and np.all(counts == 32)
    assert len(np.unique(d["seeds"], axis=0)) == 128
    dims = (128, 12, 48)
    assert d["route"].shape == dims+(12,) and d["pred"].shape == dims+(3,)
    assert all(np.isfinite(v).all() for v in d.values())
    assert all(((0 <= d[k]) & (d[k] <= 1)).all() for k in ("pred", "pred_change"))
    assert ((d["route"][..., [0, 5, 6]] >= 2) == PAID[:, None]).all()
    assert np.isin(d["diag"], [0, 1, 2]).all()
    s, b = d["bounds"].T
    assert np.all((s >= 1) & (b-s >= 9) & (b <= 39))
    inside = (TICKS >= s[:, None]) & (TICKS < b[:, None])
    expected = d["cause"][:, PAIR].copy()
    expected[:, 6:8] = (expected[:, 6:8]+inside[:, None]) % 3
    assert np.array_equal(d["cause"], expected)
    return d


def main(src, dst):
    dst.mkdir(parents=True, exist_ok=False)
    report = {}
    for panel in PANELS:
        path = src / (panel + ".npz")
        d = read(path, panel)
        z = metrics(d)
        z.update(reaction_times(d, z))
        np.savez_compressed(dst / path.name, **z)
        row = report[panel] = evaluate(z)
        row["input_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        print(panel, json.dumps(row, sort_keys=True, allow_nan=False))
    for k in ("primary", "practical"):
        report[k] = all(report[p][k] for p in PANELS)
    report["passed"] = report["practical"]
    (dst / "summary.json").write_text(json.dumps(report, indent=2, sort_keys=True,
                                                  allow_nan=False)+"\n", encoding="utf-8")
    print("D-temporal-24", {k: report[k] for k in ("primary", "practical", "passed")})


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
