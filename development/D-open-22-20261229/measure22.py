"""Prespecified comparisons. Paired bootstrap over whole lives."""

import json
from pathlib import Path
import numpy as np
from agent22 import METHODS, rng
from trial22 import SEEDS, PATHS, FORKS, LIMIT, FIELDS

HIT = FIELDS.index("hit")
MSE = FIELDS.index("mse")


def delay(x):
    complete = np.flatnonzero(np.convolve(x, np.ones(8), "valid") >= 6)
    return int(complete[0] + 8) if len(complete) else len(x) + 1


def per_life(z):
    a = z["rows"]
    c = z["cuts"]
    out = {}
    for i, name in enumerate(PATHS):
        b = a[i]
        out[name + "_whole"] = b[:, :, [HIT, MSE]].mean(0)
        for stage in range(4):
            q = b[c[stage] : c[stage + 1]]
            key = f"{name}_{stage}"
            out[key] = q[:, :, [HIT, MSE]].mean(0)
            out[key + "_early"] = q[:LIMIT, :, [HIT, MSE]].mean(0)
            delays = np.array([delay(v) for v in q[:, :, HIT].T])
            out[key + "_delay"] = np.stack([delays, delays > len(q)], axis=1)
        active = b[c[2] - 1, 0, 2]
        out[name + "_alarm"] = float((b[c[2] + 1 : c[2] + 12, 0, 3] == active).any())
        out[name + "_alerts"] = (b[:, 0, 3] >= 0).sum()
        out[name + "_archive"] = len(z[f"birth{i}_0"]) - 1
        out[name + "_to_A"] = (b[c[2] : c[3], 0, 2] == 1).mean()
    for r, (name, stage) in enumerate(FORKS):
        key = f"{name}_{stage}"
        i = PATHS.index(name)
        birth = z[f"birth{i}_0"]
        ok = np.flatnonzero((birth > c[1]) & (birth <= c[2])) if stage == 3 else [1]
        q = a[i, c[stage] : c[stage] + LIMIT, 0]
        used = np.isin(q[:, 2], ok)
        out[key + "_reuse"] = float((used * q[:, HIT]).sum())
        out[key + "_frozen"] = z["diagnostic"][r][:, :, [HIT, MSE]].mean(0)
    return out


def interval(x, idx):
    return [float(np.mean(x)), *np.quantile(x[idx].mean(1), [0.025, 0.975]).tolist()]


def stats(data, s):
    idx = rng(s, 704).integers(len(data), size=(5000, len(data)))
    m = {k: np.stack([r[k] for r in data]) for k in data[0]}
    out = {k: v.mean(0).tolist() for k, v in m.items()}
    for k in ("ABAB_2", "ABAB_3", "ABCB_3"):
        v = m[k + "_frozen"]
        out[k + "_vs_locked"] = interval(v[:, 0, 0] - v[:, 1, 0], idx)
        out[k + "_vs_removed"] = interval(v[:, 0, 0] - v[:, 2, 0], idx)
        out[k + "_quota"] = int((m[k + "_reuse"] >= 12).sum())

    def error(v, j):
        diff = v[:, j, 1] - v[:, 0, 1]
        return dict(
            gain=interval(diff, idx), relative=float(diff.mean() / v[:, j, 1].mean())
        )

    for stage in (2, 3):
        v = m[f"ABAB_{stage}_early"]
        for j in range(1, len(METHODS)):
            out[f"ABAB_{stage}_vs_{METHODS[j]}"] = error(v, j)
    out["learned"] = error((m["ABAB_2_early"] + m["ABAB_3_early"]) / 2, 3)
    out["novel_ratio"] = out["ABCB_2"][0][1] / out["ABCB_2"][1][1]
    out["stable_drop"] = out["AAAA_whole"][4][0] - out["AAAA_whole"][0][0]

    def better(row, minimum):
        return row["relative"] >= minimum and row["gain"][1] > 0

    def higher(row, minimum):
        return row[0] >= minimum and row[1] > 0

    out["criteria"] = dict(
        detect=out["ABAB_alarm"] >= 0.7 and out["ABBB_alarm"] <= 0.2,
        recall=better(out["ABAB_2_vs_continuous"], 0.25)
        and min(out["ABAB_2_quota"], out["ABAB_3_quota"]) >= 0.7 * len(data),
        intervention=all(
            higher(out[f"ABAB_{stage}_vs_locked"], 0.2) for stage in (2, 3)
        )
        and higher(out["ABAB_3_vs_removed"], 0.15),
        selective=out["novel_ratio"] <= 1.1 and out["stable_drop"] <= 0.05,
        learned=better(out["learned"], 0.05),
    )
    return out


def report(folder=Path("raw")):
    out = {}
    pooled = []
    for s in SEEDS:
        data = []
        for i in range(10):
            with np.load(folder / f"life{s+100+i}.npz") as f:
                data.append(per_life(f))
        out[s] = stats(data, s)
        pooled.extend(data)
    out["pooled"] = stats(pooled, 22)
    return json.dumps(out, indent=2, allow_nan=False) + "\n"


if __name__ == "__main__":
    text = report()
    with Path("summary.json").open("x") as f:
        f.write(text)
