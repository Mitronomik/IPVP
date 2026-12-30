"""Registered life-level endpoints. Paths and hidden outcomes used only for scoring."""

import json
from pathlib import Path
import numpy as np
from agent31 import BUDGET, UNIT, PATHS, METHODS, N, SEEDS, JOBS, rng


def cost(z):
    ch, answer, left, old, alt = np.moveaxis(z["events"].astype(int), -1, 0)
    paid = ch >= 0
    units = paid * z["price"][None, :, None]
    np.testing.assert_array_equal(left, BUDGET - units.cumsum(1))
    assert left.min() >= 0 and np.isin(answer, [0, 1]).all()
    cache = z["cache"][np.arange(N)[None, :], z["fields"]]
    loss = np.take_along_axis(cache[:, :, 4:], answer, axis=2)
    return units, loss, loss + UNIT * units


def per(z):
    units, loss, J = cost(z)
    ch, answer, left, old, alt = np.moveaxis(z["events"].astype(int), -1, 0)
    buy = ch >= 0
    change = buy != old
    p, q, c = np.moveaxis(z["traces"][..., :3], -1, 0)
    ideal = ((p - q) * z["gap"][None, :, None] > c) & (
        left + units >= z["price"][None, :, None]
    )
    gap = ideal != old
    fixed = gap & change
    cut, back = int(z["cut"]), int(z["back"])
    count = gap[:, -96:].sum(1)
    out = dict(
        path=J.mean(1),
        mse=loss.mean(1),
        checks=buy.sum(1),
        spent=units.sum(1),
        changes=change.mean(1),
        late=change[:, -64:].mean(1),
        opportunities=count,
        fixed=fixed[:, -96:].sum(1) / np.maximum(1, count),
        none=(count == 0) * 1.0,
        during=change[3, cut:back].any(0) * 1.0,
        primary=J[[1, 2, 4]].mean((0, 1)),
        four=J[[1, 2, 4, 6]].mean((0, 1)),
    )
    for i, k in enumerate(PATHS):
        out[k] = out["path"][i]
    for i in (1, 2):
        hit = change[i, cut:] & (buy[i, cut:] == (i == 1))
        delay = np.where(hit.any(0), hit.argmax(0) + 1, -1)
        out[PATHS[i] + "_time"] = delay
        out[PATHS[i] + "_fast"] = ((delay > 0) & (delay <= 48)) * 1.0
    return out


def stats(items, seed):
    data = {k: np.stack([i[k] for i in items]) for k in items[0]}
    out = {k: v.mean(0).tolist() for k, v in data.items() if not k.endswith("_time")}
    idx = rng(seed, 314).integers(len(items), size=(5000, len(items)))
    intervals = {}

    def win(k, m, threshold):
        obj = data[k]
        other = obj[:, METHODS.index(m)]
        diff = other - obj[:, 0]
        lo, hi = np.percentile(diff[idx].mean(1), [2.5, 97.5])
        rel = diff.mean() / other.mean()
        intervals[k + "_" + m] = [diff.mean(), lo, hi, rel]
        return bool(rel >= threshold and lo > 0)

    tests = {
        "detect_U": out["U_fast"][0] >= 0.7,
        "detect_M": out["M_fast"][0] >= 0.7,
        "fix_U": out["fixed"][1][0] >= 0.7,
        "fix_M": out["fixed"][2][0] >= 0.7,
        "specific_A": out["changes"][0][0] <= 0.03,
        "specific_K": out["changes"][5][0] <= 0.03,
        "gain_U": win("U", "off", 0.10),
        "gain_M": win("M", "off", 0.10),
        "gain_all": win("primary", "off", 0.10),
        "gain_relearn": win("primary", "relearn", 0.10),
        "gain_lag": win("primary", "lag", 0.03),
        "near_intact": out["primary"][0] <= 1.1 * out["primary"][6],
        "gain_O": win("O", "off", 0),
        "respond_R": out["during"][0] >= 0.8,
        "return_R": out["late"][3][0] <= 0.03,
        "gain_R": win("R", "off", 0),
        "safe_A": out["A"][0] <= 1.05 * out["A"][1],
        "safe_K": out["K"][0] <= 1.05 * out["K"][1],
        "restrain_G": out["fixed"][6][0] <= 0.2,
        "safe_G": out["G"][0] <= 1.05 * out["G"][1],
        "gain_mismatch": win("four", "mismatch", 0.03),
    }
    for k in ("primary", "four"):
        win(k, "replace", 0)
    out.update(intervals=intervals, tests=tests, passed=all(tests.values()))
    return out


def report(items):
    return dict(
        methods=METHODS,
        paths=PATHS,
        series=[stats(items[i * 10 : i * 10 + 10], s) for i, s in enumerate(SEEDS)],
        pooled=stats(items, 2610000),
    )


if __name__ == "__main__":
    items = []
    for seed in JOBS:
        with np.load(Path("raw") / f"life{seed}.npz", allow_pickle=False) as z:
            items.append(per(dict(z)))
    with open("summary.json", "x") as f:
        json.dump(report(items), f, indent=2, allow_nan=False)
        f.write("\n")
