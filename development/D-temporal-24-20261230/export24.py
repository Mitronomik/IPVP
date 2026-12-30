"""Descriptive tables. No thresholds or test decisions are derived here."""
import csv
import gzip
import io
import json
from pathlib import Path
import sys

import numpy as np


SCENARIOS = ["stable", "swap", "memory", "physical", "both", "joint"]
MODES = {0: "full", 5: "nohistory", 6: "nofeedback"}
TIME = np.arange(48)


def save(path, rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    data = stream.getvalue().encode("utf-8")
    if path.suffix == ".gz":
        data = gzip.compress(data, mtime=0)
    path.write_bytes(data)
    print(path.name, len(rows), "rows")


def tests(panel, summary, z, data):
    effects = []
    for family in ("tests", "checks", "residuals"):
        for key, row in summary[family].items():
            data["tests.csv"].append(dict(panel=panel, family=family, metric=key,
                mean=row["mean"], low=row["low"], high=row["high"], p=row["p"],
                holm=row.get("holm", ""), passed=row.get("passed", ""),
                positive=row["positive"], negative=row["negative"],
                **{"series"+str(j+1): x for j, x in enumerate(row["series"])}))
            effects.append(key+"_residual" if family == "residuals" else key)
    effects += ["memory_drop", "sensor_drop_early"]
    for i, (seed, line) in enumerate(z["seeds"]):
        s, b = z["bounds"][i]
        data["lines.csv"].append(dict(panel=panel, seed=seed, line=line, s=s, b=b,
                                       **{k: z[k][i] for k in effects}))


def timings(panel, z, data):
    s, b = z["bounds"].T
    for i, (seed, line) in enumerate(z["seeds"]):
        for j in (0, 1):
            values = {k: v[i, j] for k, v in z.items() if k.endswith(("_once", "_twice"))}
            anchor = {"first_"+sc: z["first"][i, w*2+j] for w, sc in enumerate(SCENARIOS[1:], 1)}
            data["events.csv"].append(dict(panel=panel, seed=seed, line=line, initial="AB"[j],
                                           s=s[i], b=b[i], **anchor, **values))
    for k in sorted(z):
        if not k.endswith(("_once", "_twice")):
            continue
        name, clock, streak = k.split("_")
        t = z[k]
        stop = np.broadcast_to((np.full_like(b, 48) if name == "reset" else b)[:, None], t.shape)
        start = np.broadcast_to((b if name == "reset" else s)[:, None], t.shape)
        if clock == "available":
            w = 2*SCENARIOS.index(name)
            start = z["first"][:, w:w+2]
        valid = start >= 0
        detected = valid & (t >= 0)
        delay = np.where(detected, t, stop)-start
        data["delays.csv"].append(dict(panel=panel, event=name, clock=clock, streak=streak,
            trajectories=t.size, without_start=t.size-valid.sum(), observed=detected.sum(),
            missed=valid.sum()-detected.sum(), restricted_delay=mean(delay[valid]),
            delay_if_observed=mean(delay[detected]), mean_window=mean((stop-start)[valid])))


def mean(values):
    return float(np.mean(values)) if values.size else ""


def calibration(panel, d, data):
    s, b = d["bounds"].T[:, :, None]
    masks = {"before": (TIME > 0) & (TIME < s), "s": TIME == s,
             "during": (TIME > s) & (TIME < b), "b": TIME == b, "after": TIME > b}
    cause = d["cause"]
    prev = np.roll(cause, 1, axis=2)
    truth = {"change": cause != prev, "memory": d["cue"] == prev,
             "A": d["diag"][..., 0] == cause, "B": d["diag"][..., 1] == cause}
    prediction = {"change": d["pred_change"], "memory": d["pred"][..., 0],
                  "A": d["pred"][..., 1], "B": d["pred"][..., 2]}
    for w in range(12):
        for phase, mask in masks.items():
            for kind, labels in truth.items():
                target = labels[:, w][mask]
                prob = prediction[kind][:, w][mask]
                data["calibration.csv"].append(dict(panel=panel, scenario=SCENARIOS[w//2],
                    initial="AB"[w % 2], phase=phase, head=kind, count=target.size,
                    predicted=mean(prob), observed=mean(target), brier=mean((prob-target)**2)))


def behaviors(panel, d, z, data):
    s, b = z["bounds"].T[:, :, None]
    windows = {
        "before": TIME < s,
        "early": (TIME >= s) & (TIME < s+9),
        "late": (TIME < b) & (TIME >= b-9),
        "return": (TIME >= b) & (TIME < b+9),
        "end": TIME >= 39,
        "all": TIME >= 0,
    }
    for w in range(12):
        j = w % 2
        for mode, name in MODES.items():
            route = d["route"][:, w, :, mode]
            change = d["action"][:, w, :, mode] != d["action"][:, j, :, mode]
            for phase, times in windows.items():
                mask = np.broadcast_to(times, route.shape)
                paid = mask & (route >= 2)
                free = mask & (route < 2)
                data["behavior.csv"].append(dict(panel=panel, scenario=SCENARIOS[w//2],
                    initial="AB"[j], policy=name, phase=phase, count=mask.sum(),
                    old_if_paid=mean(route[paid] == 2+j), memory_if_free=mean(route[free] == 1),
                    changed_vs_stable=mean(change[mask]), J=mean(d["J"][:, w, :, mode][mask])))
        for anchor, start, stop in [("s", s, b), ("b", b, np.full_like(b, 48)),
                                     ("available", z["first"][:, w, None], b)]:
            for offset in range(48):
                m = (TIME == start+offset) & (TIME < stop) & (start >= 0)
                if not m.any():
                    break
                r = d["route"][:, w, :, 0][m]
                base = d["route"][:, j, :, 0][m]
                pa, fr = r >= 2, r < 2
                data["curves.csv"].append(dict(panel=panel, scenario=SCENARIOS[w//2], initial="AB"[j],
                    clock=anchor, offset=offset, count=r.size, paid=pa.sum(), free=fr.sum(),
                    old_if_paid=mean(r[pa] == 2+j), memory_if_free=mean(r[fr] == 1),
                    stable_old_if_paid=mean(base[pa] == 2+j), stable_memory_if_free=mean(base[fr] == 1),
                    mem_drop=mean(z["mem_drop"][:, w][m]), sensor_drop=mean(z["sensor_drop"][:, w][m]),
                    exchange=mean(z["price"][:, j][m]) if w//2 == 3 else "",
                    J=mean(d["J"][:, w, :, 0][m])))


def raw(panel, d, z, data):
    for i, (seed, line) in enumerate(z["seeds"]):
        s, b = z["bounds"][i]
        for w in range(12):
            j = w % 2
            def compact(x):
                return "".join(str(v) for v in x)
            data["tracks.csv.gz"].append(dict(panel=panel, seed=seed, line=line,
                scenario=SCENARIOS[w//2], initial="AB"[j], s=s, b=b, first=z["first"][i, w],
                cause=compact(d["cause"][i, w]), cue="-"+compact(d["cue"][i, w, 1:]),
                sensor_A=compact(d["diag"][i, w, :, 0]), sensor_B=compact(d["diag"][i, w, :, 1]),
                **{f"{name}_{field}": compact(d[field][i, w, :, mode])
                   for mode, name in MODES.items() for field in ("route", "action")}))


def main(life, results, dest):
    dest.mkdir(parents=True, exist_ok=False)
    summary = json.loads((results / "summary.json").read_text())
    data = {k: [] for k in ["lines.csv", "tests.csv", "events.csv", "delays.csv", "behavior.csv",
                            "calibration.csv", "curves.csv", "tracks.csv.gz"]}
    for panel in ["test", "confirm"]:
        with np.load(life/(panel+".npz"), allow_pickle=False) as src:
            d = {k: src[k] for k in ["bounds", "route", "action", "diag", "cause", "cue", "J", "pred", "pred_change"]}
        with np.load(results/(panel+".npz"), allow_pickle=False) as src:
            z = dict(src)
        tests(panel, summary[panel], z, data)
        timings(panel, z, data)
        calibration(panel, d, data)
        behaviors(panel, d, z, data)
        raw(panel, d, z, data)
    for name, rows in data.items():
        save(dest / name, rows)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
