"""Prespecified paired comparisons and historical audit."""

import csv
import json
from pathlib import Path
import numpy as np
from agent20 import PREV, rng
from world20 import SEEDS, KINDS
from run20 import GROUPS, FIELDS


def interval(x, idx):
    return [float(x.mean()), *np.quantile(x[idx].mean(1), [0.025, 0.975]).tolist()]


def compare(m, seed):
    idx = rng(seed, 509).integers(len(m), size=(5000, len(m)))
    out = {}
    for j, key in enumerate(GROUPS):
        v = m[:, :, j, :]
        out[key] = {
            k: float(v[:, :, i].mean()) for i, k in enumerate(FIELDS) if i not in (4, 5)
        }
        gap = (v[:, :, 0] - m[:, :, 0, 0]).mean(1)
        out[key].update(
            gain=interval(gap, idx),
            relative=float(gap.mean() / max(v[:, :, 0].mean(), 1.0e-12)),
            hit_gain=interval((m[:, :, 0, 1] - v[:, :, 1]).mean(1), idx),
        )
    out["n"] = int(m.shape[0] * m.shape[1])
    out["strict_count"] = int(m[:, :, 0, 4].sum())
    return out


def subset(m, mask):
    return m[mask].reshape(len(m), -1, *m.shape[2:])


def main(m, kind, s):
    out = {k: compare(subset(m, kind == j), s) for j, k in enumerate(KINDS)}
    out["combined"] = compare(subset(m, kind < 2), s)
    single, pair, both = out["single"], out["pair"], out["combined"]

    def success(v, min_gain):
        return v["relative"] >= min_gain and v["gain"][1] > 0

    out["criteria"] = dict(
        retrieve=all(
            success(single[k], 0.1)
            and single[k]["hit_gain"][0] >= 0.15
            and single[k]["hit_gain"][1] > 0
            for k in ("global", "random")
        ),
        compose=success(pair["alone"], 0.1)
        and pair["strict_count"] >= 0.25 * pair["n"],
        improve=all(success(both[k], 0.05) for k in ("frozen", "shuffled"))
        and both["frozen"]["hit_gain"][0] >= 0,
    )
    return out


def prior_cases():
    with (PREV / "cases.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if int(r["section"]) > 12]
    assert [(int(r["seed"]), int(r["section"])) for r in rows] == [
        (s - 100000 + 100 + i, j)
        for s in SEEDS
        for i in range(10)
        for j in range(13, 21)
    ]
    known, offered = [
        np.array([bool(int(r[k])) for r in rows]).reshape(-1, 8)
        for k in ("known", "offered")
    ]
    return known, known & ~offered


def historical(m, known):
    expected, missed = prior_cases()
    assert np.array_equal(expected, known)
    out = {"all": compare(m, 20)}
    for label, mask in (("known", known), ("absent", ~known), ("missed", missed)):
        v = m[mask]
        out[label] = dict(n=len(v))
        for j, name in enumerate(GROUPS):
            out[label][name] = dict(
                mse=float(v[:, j, 0].mean()),
                hits=int(v[:, j, 1].sum()),
                correct=int(v[:, j, 3].sum()),
            )
    a, b = out["all"]["global"], out["all"]["frozen"]
    out["criteria"] = dict(
        hits=out["known"]["learned"]["hits"] - out["known"]["global"]["hits"]
        >= 0.15 * int(known.sum()),
        gain=a["relative"] >= 0.1 and a["gain"][1] > 0,
        stable=b["relative"] >= -0.05,
    )
    return out


def report(folder=Path("raw")):
    out = {}
    data = []
    for s in SEEDS:
        with np.load(folder / f"main{s}.npz") as f, np.load(
            folder / f"history{s}.npz"
        ) as z:
            m, k, h, b = f["test_metrics"], f["test_kind"], z["metrics"], z["known"]
        data.append((m, k, h, b))
        out[s] = main(m, k, s)
    m, k, h, b = [np.concatenate(v) for v in zip(*data)]
    out["pooled"] = main(m, k, 20)
    out["history"] = historical(h, b)
    return json.dumps(out, indent=2, allow_nan=False) + "\n"


if __name__ == "__main__":
    with Path("summary.json").open("x") as f:
        f.write(report())
