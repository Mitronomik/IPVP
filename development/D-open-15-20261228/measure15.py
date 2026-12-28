"""Summarize complete lives; one bootstrap unit per base seed."""

from pathlib import Path
import json
import numpy as np
from agent15 import POLICIES, rng, RATE
from world15 import SEEDS, MODES


def one(z, i):
    cuts, orders = z["cuts"], z["orders"]
    errors = z["err"][i]
    units = 4 + 2 * z["width"][i]
    events = z["events"][z["events"][:, 0] == i]
    edits = z["edits"][z["edits"][:, 0] == i]
    added = edits[edits[:, 2] == 1]
    memory = {}
    alarms = []
    recall = []
    for _, t, alarm, save, anchor, key in events:
        if alarm:
            alarms.append(int(t))
        if save >= 0:
            assert 0 <= anchor <= t
            memory[save] = orders[np.searchsorted(cuts[1:], anchor, side="right")]
        if key >= 0:
            recall.append((t, memory[key]))
    late = {}
    by_order = {}
    detected = hit = returns = 0
    latency = []
    early = []
    for j, d in enumerate(orders):
        b, e = cuts[j : j + 2]
        by_order.setdefault(int(d), []).append(float(errors[b:e].mean()))
        if j:
            delays = [t - b + 1 for t in alarms if b <= t < b + 24]
            if delays:
                detected += 1
                latency.append(int(min(delays)))
        if d in orders[:j]:
            hit += int(any(b <= t < b + 24 and origin == d for t, origin in recall))
            returns += 1
            early.append(errors[b : b + 32].mean())
        else:
            late[int(d)] = float(units[e - 32 : e].mean())
    result = dict(
        mse=float(errors.mean()),
        n=len(errors),
        late=late,
        by_order=by_order,
        switches=len(orders) - 1,
        detected=detected,
        alarms=len(alarms),
        delays=latency,
        hits=hit,
        returns=returns,
        recalls=len(recall),
        first32=float(np.mean(early)) if early else None,
        add=len(added),
        useful=int((added[:, 5] <= 0.98 * added[:, 4]).sum()),
        trim=len(edits) - len(added),
        mean_units=float(units.mean()),
        max_units=int(units.max()),
        spent=int(z["end"][i, 0]),
        skips=int(z["end"][i, 1]),
        peak=int(z["end"][i, 2]),
        archive=int(z["end"][i, 4]),
    )
    if 8 in late:
        result["difference"] = (late[6] + late[8] - late[1] - late[2]) / 2
    return result


def interval(values, idx):
    x = np.array(values)
    return [float(x.mean()), *np.quantile(x[idx].mean(1), [0.025, 0.975]).tolist()]


def ratio(x, y):
    return x / y if y else None


def analyze(records, seed, policies=POLICIES):
    idx = rng(seed, 177).integers(len(records), size=(5000, len(records)))
    out = {}
    for mode in MODES:
        groups = {}
        for p in policies:
            data = [r[mode][p] for r in records]

            def values(k):
                return np.array([a[k] for a in data])

            def contrast(k):
                return interval(
                    values(k) - [a[mode]["learned"][k] for a in records], idx
                )

            names = (
                "switches",
                "detected",
                "alarms",
                "hits",
                "returns",
                "recalls",
                "add",
                "useful",
                "trim",
                "skips",
                "spent",
                "n",
            )
            d = {key: int(values(key).sum()) for key in names}
            delays = [j for a in data for j in a["delays"]]
            d.update(
                mse=float(values("mse").mean()),
                gain=contrast("mse"),
                precision=ratio(d["detected"], d["alarms"]),
                sensitivity=ratio(d["detected"], d["switches"]),
                median_delay=float(np.median(delays)) if delays else None,
                recall_rate=ratio(d["hits"], d["returns"]),
                helpful=ratio(d["useful"], d["add"]),
                usage=d["spent"] / (d["n"] * RATE),
                peak=int(values("peak").max()),
                mean_units=float(values("mean_units").mean()),
                max_units=int(values("max_units").max()),
                archive=float(values("archive").mean()),
                late={
                    k: float(np.mean([x["late"][k] for x in data]))
                    for k in data[0]["late"]
                },
                by_order={
                    k: float(np.mean([x["by_order"][k] for x in data]))
                    for k in data[0]["by_order"]
                },
            )
            if d["returns"]:
                d.update(
                    first32=float(values("first32").mean()),
                    early_gain=contrast("first32"),
                )
            if mode == "open":
                d["difference"] = float(values("difference").mean())
            groups[p] = d
        out[mode] = groups
    if seed in SEEDS:
        p = out["open"]
        a = p["learned"]
        cold = p["no_archive"]
        checks = dict(
            detection=(a["precision"] or 0) >= 0.75
            and a["sensitivity"] >= 0.75
            and all(
                out[m]["learned"]["alarms"] <= len(records) for m in ("stable", "noise")
            ),
            growth=a["difference"] >= 4 and a["add"] >= 30 and a["helpful"] >= 0.6,
            reuse=a["recall_rate"] >= 0.6
            and a["first32"] <= 0.85 * cold["first32"]
            and cold["early_gain"][1] > 0,
            controls=all(
                p[k]["gain"][1] > 0 for k in ("base", "small", "large", "scheduled")
            ),
            heuristic=p["heuristic"]["gain"][1] > 0,
        )
        out["checks"] = checks
        out["joint"] = all(
            checks[k] for k in ("detection", "growth", "reuse", "controls")
        )
    return out


def report():
    trials = {}
    summary = {}
    pooled = []
    for s in SEEDS:
        runs = [{} for _ in range(10)]
        for mode in MODES:
            with np.load(f"raw/{mode}{s}.npz") as f:
                for i, r in enumerate(runs):
                    z = {
                        k.split("_", 1)[1]: f[k]
                        for k in f.files
                        if k.startswith(f"{i}_")
                    }
                    r[mode] = {p: one(z, j) for j, p in enumerate(POLICIES)}
        trials[s] = runs
        summary[s] = analyze(runs, s)
        pooled.extend(runs)
    summary["pooled"] = analyze(pooled, 15)
    return (
        json.dumps(summary, indent=2, allow_nan=False) + "\n",
        json.dumps(trials, separators=(",", ":"), allow_nan=False) + "\n",
    )


if __name__ == "__main__":
    for p, s in zip(("summary.json", "lives.json"), report()):
        Path(p).write_text(s)
