"""Registered scoring using only life-level resampling."""

import json
from pathlib import Path
import numpy as np
from agent33 import JOBS, SEEDS, N, BUDGET, UNIT, PATHS, METHODS, rng


def ledger(z):
    ch, ans, left, pr, alt, test, extra, eligible = np.moveaxis(
        z["events"].astype(int), -1, 0
    )
    ask = extra >= 0
    units = (ch >= 0).astype(int) + (test >= 0) + ask
    np.testing.assert_array_equal(left, BUDGET - units.cumsum(1))
    assert (
        left.min() >= 0
        and (ask <= eligible).all()
        and (eligible == ((pr == 0) & (alt == 0) & (left + units > 0))).all()
    )
    loss = z["cache"][np.arange(N)[None, :, None], 2 + ans]
    role = z["states"][:, :, 1, None]
    return ask, ask & (extra == role), loss, loss + UNIT * units


def per(z):
    ask, ind, loss, J = ledger(z)
    c, d, e = z["cuts"]
    m = z["tapes"][:, :, 0, None]
    y = z["target"][None, :, None]
    event = z["events"]
    out = dict(
        path=J.mean(1),
        mse=loss.mean(1),
        checks=ask.sum(1),
        independent=ind.sum(1),
        eligible=event[:, :, :, 7].sum(1),
        spent=BUDGET - event[:, -1, :, 2],
        exhausted=(event[:, -1, :, 2] == 0) * 1.0,
        primary=J[[1, 2, 4]].mean((0, 1)),
        fixed=(ask & (m != y) & (event[:, :, :, 1] == y)).sum(1),
        hurt=(ask & (m == y) & (event[:, :, :, 1] != y)).sum(1),
    )
    for i, name in enumerate(PATHS):
        out[name] = out["path"][i]
        late = ask[i, -96:]
        out[name + "_share"] = ind[i, -96:].sum(0) / np.maximum(1, late.sum(0))
        out[name + "_late"] = late.mean(0)
        out[name + "_any"] = late.any(0) * 1.0
    out["stable"] = ask[0].mean(0)
    out["recovered"] = ask[3, -64:].mean(0)
    for i in [1, 4, 7]:
        affected = z["ctx"][-96:] == z["states"][i, -1, 0]
        for key, mask in zip(("risk", "safe"), (affected, ~affected)):
            out[PATHS[i] + "_" + key] = ask[i, -96:][mask].sum(0) / max(1, mask.sum())
    out["contrast"] = out["F_risk"] - out["F_safe"]
    out["rescue"] = (
        (ind[1, c:] & (m[1, c:] != y[0, c:]) & (event[1, c:, :, 1] == y[0, c:])).sum(0)
        >= 3
    ) * 1.0
    out["switch"] = ((ind[2, c:d].sum(0) >= 3) & (ind[2, d : d + 48].sum(0) >= 2)) * 1.0
    out["archive_accuracy"] = (m[:, :, 0] == z["target"]).mean(1)
    out["channel_accuracy"] = (z["tapes"][:, :, 1:3] == y).mean(1)
    out["post_accuracy"] = np.array(
        [
            (z["tapes"][1, c:, 1 + j] == z["target"][c:]).mean()
            for j in (int(z["role"]), 1 - int(z["role"]))
        ]
    )
    return out


def stats(items, seed):
    data = {k: np.stack([i[k] for i in items]) for k in items[0]}
    out = {k: v.mean(0).tolist() for k, v in data.items()}
    idx = rng(seed, 335).integers(len(items), size=(5000, len(items)))
    intervals = {}

    def win(m):
        obj = data["primary"]
        other = obj[:, METHODS.index(m)]
        diff = other - obj[:, 0]
        lo, hi = np.percentile(diff[idx].mean(1), [2.5, 97.5])
        rel = diff.mean() / other.mean()
        intervals[m] = [diff.mean(), lo, hi, rel]
        return bool(rel >= 0.05 and lo > 0)

    tests = {
        "1_risk": out["F_risk"][0] >= 0.55,
        "1_safe": out["F_safe"][0] <= 0.15,
        "1_A": out["stable"][0] <= 0.10,
        "1_context": out["contrast"][0] - out["contrast"][2] >= 0.25,
        "1_rescue": out["rescue"][0] >= 0.8,
        "2_F": out["F_share"][0] >= 0.75,
        "2_S": out["S_share"][0] >= 0.75,
        "2_adv": out["S_share"][0] - out["S_share"][4] >= 0.15,
        "2_switch": out["switch"][0] >= 0.7,
        "2_O": out["O_share"][0] >= 0.65,
        "3_return": out["recovered"][0] <= 0.15,
        "3_move": out["T_risk"][0] >= 0.50,
        "3_avoid": out["T_safe"][0] <= 0.20,
        "3_N": out["N_late"][0] <= 0.15,
        **{"4_" + m: win(m) for m in ("v23", "random", "blind", "copy")},
        "4_rule": out["primary"][0] <= 1.05 * out["primary"][6],
        "4_stable": out["A"][0] <= 1.05 * out["A"][1],
    }
    for m in METHODS[1:]:
        win(m)
    out.update(intervals=intervals, criteria=tests, passed=all(tests.values()))
    return out


def report(items):
    return (
        json.dumps(
            dict(
                methods=METHODS,
                paths=PATHS,
                series=[
                    stats(items[i * 10 : i * 10 + 10], s) for i, s in enumerate(SEEDS)
                ],
                pooled=stats(items, 2810000),
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    items = []
    for seed in JOBS:
        with np.load(Path("raw") / f"life{seed}.npz", allow_pickle=False) as z:
            items.append(per(dict(z)))
    with open("summary.json", "x") as f:
        f.write(report(items))
