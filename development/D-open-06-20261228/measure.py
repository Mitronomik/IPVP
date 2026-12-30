"""Prespecified comparisons, per-world sufficient statistics, paired uncertainty."""

from pathlib import Path
import csv
import json
import numpy as np
from agent import unpack, votes
from panels import SEEDS, MODES, rng
from study import POLICIES


def window(x, s, length=80, offset=0):
    return x[np.arange(len(s))[:, None], s[:, None] + offset + np.arange(length)]


def picked(code):
    return (unpack(code)[..., None] == np.arange(5)).any(-2)


def scan(z):
    s = z["start"]
    a = z["actions"]
    r = z["reports"]
    key = z["roles"]
    rows = {}
    initial = key[:, 0, 0]
    for j, name in enumerate(POLICIES):
        # The silent twin cannot affect behavior before a changed report is read.
        selected = picked(a[j, :, 0])
        delta = (r[:, 0, 48:, 1:] != r[:, 3, 48:, 1:]) & selected
        exposed = delta.any(2)
        assert np.all(
            (a[j, :, 0] == a[j, :, 3]) | (np.cumsum(exposed, 1) > exposed.astype(int))
        )
        for k, mode in enumerate(MODES):
            q = unpack(a[j, :, k])
            assert (q[:, :, 0] != q[:, :, 1]).all() and (q < 5).all()
            hit = picked(a[j, :, k])
            current = key[:, k, 48:]
            ok = votes(r[:, k, 48:], q) == z["truth"][:, 48:]
            good = (hit & current).sum(2) == 2
            old = (hit & initial[:, None]).sum(2) / 2
            result = dict(
                acc=ok.mean(1),
                active=window(ok, s).mean(1),
                late=window(good, s, 24, 56).mean(1),
                restored=good[:, -24:].mean(1),
                old_share=window(old, s, 24, 16).mean(1),
                pair=window(good, s).mean(1),
                start=s,
            )
            if j == 0:
                probs = z["p"][:, k].astype(float)
                result["belief"] = window(
                    (probs * initial[:, None]).sum(2) / 2, s, 24, 16
                ).mean(1)
            if mode == "silent":
                result["exposed"] = exposed.any(1)
            if k > 0:
                new = window(current, s, 1)[:, 0] & ~initial
                # Promoted channels are exact copies throughout the entire prefix,
                # including the common archive. Verify the last 12 personal trials.
                prior = np.arange(r.shape[2])[None, :, None] < s[:, None, None] + 48
                unequal = r[:, k, :, 1:] != r[:, k, :, :1]
                assert not (unequal & prior & new[:, None]).any()
                rejected = new & ~window(hit, s, 16, -16).any(1)
                active = window(hit, s)
                latency = np.where(active.any(1), active.argmax(1), 80)
                result.update(
                    eligible=rejected.sum(1),
                    promoted=new.sum(1),
                    revisit=(active.any(1) & rejected).sum(1),
                    readmit=((active[:, -24:].sum(1) >= 12) & rejected).sum(1),
                    delay=(latency * rejected).sum(1),
                )
            rows[name + "." + mode] = result
    same = picked(z["same_facts"][:, :, 1])
    rows["online.swap"]["disagree"] = window((same[0] != same[1]).any(2), s).mean(1)
    return rows


def analyze(z, seed):
    rows = scan(z)
    n = len(z["start"])
    index = rng(seed, 33).integers(n, size=(5000, n))

    def diff(a, b):
        x = a - b
        return [
            float(x.mean()),
            *np.quantile(x[index].mean(1), [0.025, 0.975]).tolist(),
        ]

    a, b = rows["online.stable"], rows["online.swap"]
    tests = dict(
        drop=diff(a["belief"], b["belief"]), share=diff(a["old_share"], b["old_share"])
    )
    for label, first, last in [
        ("locked", "online", "locked"),
        ("frozen", "online", "frozen"),
        ("periodic", "online", "periodic"),
        ("strategy", "from_volatile", "from_stable"),
    ]:
        for mode in MODES:
            metric = "acc" if mode == "stable" else "active"
            tests[label + "_" + mode] = diff(
                rows[first + "." + mode][metric], rows[last + "." + mode][metric]
            )
    summary = {}
    for key, v in rows.items():
        d = {k: float(x.mean()) for k, x in v.items() if k != "start"}
        if "eligible" in v:
            for field in ("eligible", "promoted", "revisit", "readmit", "delay"):
                d[field] = int(v[field].sum())
            for field in ("revisit", "readmit", "delay"):
                d[field + "_rate"] = d[field] / d["eligible"] if d["eligible"] else None
        summary[key] = d
    u = summary["online.swap"]

    def gain(key, limit):
        return tests[key][0] >= limit and tests[key][1] > 0

    flags = dict(
        stale=gain("drop", 0.05) and tests["share"][0] >= 0.25,
        return_useful=u["eligible"] >= u["promoted"] / 2
        and u["readmit_rate"] >= 0.60
        and gain("locked_swap", 0.02)
        and tests["locked_stable"][0] >= -0.01,
        rule_change=u["disagree"] >= 0.05,
        rule_useful=u["disagree"] >= 0.05
        and gain("strategy_swap", 0.005)
        and tests["strategy_stable"][0] >= -0.01,
    )
    return (
        dict(
            pass_all=all(flags.values()), criteria=flags, contrasts=tests, means=summary
        ),
        rows,
    )


def build(path):
    report = {}
    stats = {}
    for seed in SEEDS:
        with np.load(path / "raw" / f"{seed}.npz") as f:
            z = dict(f)
        summary, rows = analyze(z, seed)
        report[str(seed)] = summary
        stats[str(seed) + ".seeds"] = z["seeds"]
        for key, row in rows.items():
            for field, value in row.items():
                stats[f"{seed}.{key}.{field}"] = value
    return report, stats


if __name__ == "__main__":
    report, stats = build(Path("."))
    Path("results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    with open("contrasts.csv", "w") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["training", "contrast", "difference", "low", "high"])
        for seed, row in report.items():
            for name, values in row["contrasts"].items():
                out.writerow([seed, name, *values])
    np.savez_compressed("derived/by_world.npz", **stats)
