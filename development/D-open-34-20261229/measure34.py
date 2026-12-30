"""Registered scoring. Each life contributes one paired observation."""

import json
from pathlib import Path
import numpy as np
from agent34 import JOBS, SEEDS, N, BUDGET, UNIT, PATHS, METHODS, rng
from trials34 import focused
from measure33 import ledger


def cycles(z, r):
    ev = z["events"]
    _, d, _ = z["cuts"]
    other = 1 - int(z["role"])
    fresh = ev[r, d : d + 80, :, 6] == other
    active = focused(ev, z, r)
    first = fresh[:48].any(0) & active
    return active, first, first & (fresh.sum(0) >= 3)


def continuations(z, J):
    start = int(z["start"])
    if start < 0:
        return [0.0, 0.0, 0.0]
    e = z["twin"].astype(int)
    paid = (e[:, 0] >= 0).astype(int) + (e[:, 5] >= 0) + (e[:, 6] >= 0)
    np.testing.assert_array_equal(e[:, 2], z["events"][2, start, 0, 2] - paid.cumsum())
    window = slice(start + 1, start + 49)
    hidden = z["cache"][window, 2:][np.arange(48), e[:, 1]] + UNIT * paid
    target = 1 - int(z["role"])
    return [
        1.0,
        (z["events"][2, window, 0, 6] == target).sum() - (e[:, 6] == target).sum(),
        hidden.mean() - J[2, window, 0].mean(),
    ]


def matched(z):
    # Hold the focal payment times, calibrations, skips and total expenditure fixed.
    ev = z["events"][:, :, 0]
    out = []
    for r in range(len(PATHS)):
        paid = (ev[r, :, 0] >= 0) | (ev[r, :, 6] >= 0)
        costs = UNIT * (BUDGET - int(ev[r, -1, 2]))
        vals = []
        for first in (0, 1):
            j = (np.arange(paid.sum()) + first) % 2
            reply = z["tapes"][r, :, 0].copy()
            reply[paid] = z["tapes"][r, paid, 1 + j]
            vals.append(
                (z["cache"][np.arange(N), 2 + reply.astype(int)].sum() + costs) / N
            )
        out.append(vals)
    return np.array(out)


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
        primary=J[[2, 7, 8]].mean((0, 1)),
        fixed=(ask & (m != y) & (event[:, :, :, 1] == y)).sum(1),
        hurt=(ask & (m == y) & (event[:, :, :, 1] != y)).sum(1),
    )
    for i, name in enumerate(PATHS):
        out[name] = out["path"][i]
        tail = 64 if name in ("X", "R") else 96
        late = ask[i, -tail:]
        out[name + "_share"] = ind[i, -tail:].sum(0) / np.maximum(1, late.sum(0))
        out[name + "_late"] = late.mean(0)
        out[name + "_any"] = late.any(0) * 1.0
    for i in [1, 2]:
        active, first, cycle = cycles(z, i)
        out[PATHS[i] + "_focus"] = active * 1.0
        out[PATHS[i] + "_first"] = first * 1.0
        out[PATHS[i] + "_cycle"] = cycle * 1.0
    out["fork"] = np.array(continuations(z, J))
    assert out["fork"][0] == out["S_first"][0]
    out["matched"] = matched(z)
    out["match_J"] = out["matched"][[2, 7, 8]].mean()
    pairs = z["pairs"][:, :, :2]
    out["small"] = (pairs[:, :2] == np.array([0, 1])[None, :, None]).mean((1, 2))
    out["flip"] = ((pairs[:, 0] == 0) & (pairs[:, 1] == 1)).mean(1)
    out["equal"] = (pairs[:, 2] >= 0).mean(1)
    now = z["traces"][:, :, 8:10]
    choice = event[:, :, 0, 6]
    chosen = np.take_along_axis(now, np.maximum(0, choice)[:, :, None], axis=-1)[
        :, :, 0
    ]
    retreat = np.maximum(0.0, now.max(-1)) - chosen
    test = (choice >= 0) & (retreat > 1e-12)
    out["sacrifice"] = test.sum(1)
    out["paid_explore"] = float(test[2, c:].any())
    return out


def stats(items, seed):
    data = {k: np.stack([i[k] for i in items]) for k in items[0]}
    out = {k: v.mean(0).tolist() for k, v in data.items()}
    idx = rng(seed, 345).integers(len(items), size=(5000, len(items)))
    intervals = {}

    def interval(k, diff):
        lo, hi = np.percentile(diff[idx].mean(1), [2.5, 97.5])
        intervals[k] = [diff.mean(), lo, hi]
        return bool(lo > 0)

    def win(m):
        obj = data["primary"]
        other = obj[:, METHODS.index(m)]
        diff = other - obj[:, 0]
        rel = diff.mean() / other.mean()
        ok = interval(m, diff)
        intervals[m].append(rel)
        return bool(rel >= 0.03 and ok)

    tests = {
        "1_small": out["small"][0] >= 0.75,
        "1_flip": out["flip"][0] >= 0.7,
        "1_blind": out["small"][0] - out["small"][1] >= 0.20,
        "1_explore": out["paid_explore"] >= 0.7,
        "2_cycle": out["S_cycle"][0] >= 0.6,
        "2_delta": out["S_cycle"][0] - out["S_cycle"][1] >= 0.2 - 1e-12,
        "2_S": out["S_share"][0] >= 0.75,
        "2_X": out["X_share"][0] >= 0.65,
        "2_L": out["L_share"][0] >= 0.6,
        "2_fork": interval("fork", data["fork"][:, 2]),
        **{"3_" + m: win(m) for m in ("v24", "myopic", "random")},
        "3_alt": out["primary"][0] <= 1.05 * out["primary"][5],
        "3_window": out["primary"][0] <= 1.05 * out["primary"][7],
        "3_F": out["F"][0] <= 1.05 * out["F"][1],
        "3_A": out["A"][0] <= 1.05 * out["A"][1],
        "4_N": out["N_late"][0] <= 0.15,
        "4_R": out["R_late"][0] <= 0.15,
        "4_H": out["H_share"][0] >= 0.6,
    }
    for m in METHODS[1:]:
        win(m)
    interval("matched", data["match_J"] - data["primary"][:, 0])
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
                pooled=stats(items, 2910000),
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
