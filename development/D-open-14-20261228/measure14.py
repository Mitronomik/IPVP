"""Clustered paired tests as registered in PROTOCOL.md."""

import json
from pathlib import Path
import numpy as np
from agent14 import POLICIES, rng
from lab14 import SEEDS


def avg(x):
    return float(np.mean(x)) if x.size else None


def rate(event, mask):
    n = int(mask.sum())
    a = int((event & mask).sum())
    return [a, n, a / n if n else None]


def ci(d, idx, den=None):
    if den is None:
        den = np.ones(len(d))
    if not den.sum():
        return [None] * 3
    denom = den[idx].sum(1)
    vals = d[idx].sum(1)[denom > 0] / denom[denom > 0]
    return [float(d.sum() / den.sum()), *np.quantile(vals, [0.025, 0.975]).tolist()]


def analysis_a(z, s):
    rows = z["rows"]
    n = len(rows)
    idx = rng(s, 167).integers(n, size=(5000, n))
    a = rows[:, 0]
    size = a[..., 0]
    made = a[..., 1].astype(bool)
    accepted = a[..., 3].astype(bool)
    binary = z["laws"][:, :, 1] >= 0
    linear = z["laws"][:, :, 0] < 0
    t = np.broadcast_to(np.arange(14), (n, 14))
    first = t < 7
    repeat = (t >= 7) & (t < 13) & ~binary
    combo = binary & (t < 13)
    used = (size > 0) & ~made
    pair = (size == 2) & combo
    spec = z["spec"]
    own = np.maximum(0, z["laws"][:, :, 0])

    def diag(label):
        value = np.take_along_axis(spec, label[..., None], axis=-1)[..., 0]
        other = (np.sum(spec, axis=-1) - value) / 2
        return value, other, value <= 0.9 * other

    target, other, match = diag(own)
    false = diag((own + 1) % 3)[2]
    single = made & ~linear & ~binary
    assert np.array_equal(single, np.isfinite(target))
    paired = ci((match.astype(int) - false).sum(1), idx, single.sum(1))
    harm = z["merge_exam"]
    bad = harm > 0.010
    records = accepted[:, :, None] & np.isfinite(harm)
    end = a[:, :, 9] - a[:, :, 8]
    out = dict(
        lives=n,
        create=rate(a[..., 7] <= 0.98 * a[..., 10], made & first),
        false_create=rate(made, linear),
        spec=rate(match, single),
        cyclic=rate(false, single),
        own_error=avg(target[single]),
        other_error=avg(other[single]),
        spec_gap=paired,
        reuse=rate(used, repeat),
        route_pair=rate(pair, combo),
        necessary=rate((z["off"] >= 1.05 * a[..., 7, None]).all(-1), pair),
        merges=int(accepted.sum()),
        attempts=int(a[..., 2].sum()),
        safe=rate(~bad.any(-1), accepted),
        harmed=rate(bad, records),
        worst_change=avg(np.array([harm[records].max()])) if records.any() else None,
        worst_final=float(end[first].max()),
        hurt_final=rate(end > 0.010, first),
        counts=dict(
            created=int(made.sum()),
            reused_one=int(((size == 1) & used).sum()),
            two=int((size == 2).sum()),
            base=int((size == 0).sum()),
        ),
        policies={},
    )
    for i, k in enumerate(POLICIES):
        r = rows[:, i]
        stats = dict(
            modules=avg(r[:, -1, 5]),
            routes=float(r[:, :, 4].sum(1).mean()),
            merge_trials=int(r[:, :, 2].sum()),
            cost=avg(r[:, :, 6]),
            mse=avg(r[:, :, 8]),
            final=avg(r[:, :, 9]),
            early_final=avg(r[:, :7, 9]),
            initial=avg(r[:, :7, 8]),
            J=avg(r[:, :, 6] + r[:, :, 8]),
            novel=avg(r[:, -1, 8]),
        )
        for name, mask in [("repeat", repeat), ("combo", combo)]:
            v = r[:, :, 8][mask].reshape(n, -1)
            ref = a[:, :, 8][mask].reshape(n, -1)
            stats[name] = avg(v)
            stats[name + "_gain"] = ci((v - ref).mean(1), idx)
        out["policies"][k] = stats
    main, scratch, one, sep = [
        out["policies"][k] for k in ("agent", "scratch", "single", "separate")
    ]
    out["module_saving"] = (
        1 - main["modules"] / sep["modules"] if sep["modules"] else None
    )
    if s in SEEDS:
        out["checks"] = dict(
            creation=out["create"][1] >= 60
            and out["create"][2] >= 0.8
            and out["false_create"][2] <= 0.1,
            specialization=bool(
                single.any() and out["spec"][2] >= 0.7 and paired[1] > 0
            ),
            reuse=out["reuse"][2] >= 0.7
            and main["repeat"] <= 0.85 * scratch["repeat"]
            and scratch["repeat_gain"][1] > 0,
            composition=out["route_pair"][2] >= 0.5
            and out["necessary"][2] >= 0.6
            and one["combo_gain"][1] > 0,
            merge=out["merges"] >= 10
            and out["module_saving"] >= 0.05
            and main["early_final"] <= sep["early_final"] + 0.005,
        )
    return out


def analysis_b(z, s):
    idx = rng(s, 168).integers(len(z["pre"]), size=(5000, len(z["pre"])))
    out = {}
    for name, q in [("all", slice(None)), ("same", [0]), ("different", [1])]:
        a = z["accepted"][:, q]
        d = z["merged"][:, q] - z["pre"][:, q]
        actual = z["actual"][:, q] - z["pre"][:, q]
        safe = (d <= 0.01).all(-1)
        out[name] = dict(
            cases=int(a.size),
            accepted=int(a.sum()),
            safe=rate(safe, a),
            rejected=rate(~a, ~safe),
            allowed=rate(a, safe),
            worst=float(actual.max()),
            pre=avg(z["pre"][:, q]),
            forced=avg(z["merged"][:, q]),
            selected=avg(z["actual"][:, q]),
            delta=ci(actual.mean((1, 2)), idx),
        )
    a = out["all"]
    if s in SEEDS:
        out["support"] = (
            a["accepted"] >= 30
            and a["safe"][2] >= 0.9
            and a["delta"][0] <= 0.003
            and a["rejected"][1] >= 20
            and a["rejected"][2] >= 0.7
        )
    return out


def report():
    result = {}
    for name, fn in [("life", analysis_a), ("pair", analysis_b)]:
        parts = []
        reports = {}
        for seed in SEEDS:
            with np.load(f"raw/{name}{seed}.npz") as f:
                part = {k: f[k] for k in f.files}
            parts.append(part)
            reports[seed] = fn(part, seed)
        pooled = {k: np.concatenate([z[k] for z in parts]) for k in parts[0]}
        reports["pooled"] = fn(pooled, 14)
        result[name] = reports
    return json.dumps(result, indent=2, allow_nan=False) + "\n"


if __name__ == "__main__":
    Path("summary.json").write_text(report())
