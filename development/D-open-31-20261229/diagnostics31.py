"""Exploratory analysis only. Hidden alternatives read here never reach a policy."""

import json
import numpy as np
from agent31 import PATHS, JOBS, N, EPS, rng
from audit26 import table, write
from measure31 import per


def extract(seed, z):
    p = per(z)
    cut, back = int(z["cut"]), int(z["back"])
    ev = z["events"][:, :, 0]
    tr = z["traces"][:, :, 0]
    first = np.flatnonzero(ev[1, cut:, 0] >= 0)[0] + cut
    np.testing.assert_array_equal(ev[1, :first], ev[6, :first])
    np.testing.assert_array_equal(tr[1, :first, :6], tr[6, :first, :6])
    assert ev[6, first, 0] == ev[1, first, 0] >= 0
    mature = tr[3, back:, 4] > 0
    i = np.flatnonzero(~mature)
    info = dict(
        seed=seed,
        U=int(p["U_time"][0]),
        M=int(p["M_time"][0]),
        R_on=int(mature[0]),
        R_first_off=int(i[0]) if len(i) else -1,
        R_end=int(z["states"][3, -1, 0, -4] > 0),
        R_replaced=int((ev[3, back:, 3] != (ev[3, back:, 0] >= 0)).sum()),
        K_changes=int((ev[5, :, 3] != (ev[5, :, 0] >= 0)).sum()),
        G_delta=p["G"][0] - p["G"][1],
        G_overhead=p["spent"][6, 0] - p["spent"][6, 1],
        primary_win=int(p["primary"][0] < p["primary"][1]),
        replace_win=int(p["primary"][0] < p["primary"][2]),
        q=tr[6, cut, 1],
        train_initial=z["curve"][0],
        train_final=z["curve"][-1],
    )
    cache = z["cache"][np.arange(N), int(z["field"])]
    m = (z["rows"][:, :, 0].sum(1) > 6).astype(int)
    idx = np.arange(N)
    for r in (1, 6):
        bought = (idx >= cut) & (ev[r, :, 0] >= 0)
        unpaid = (idx >= cut) & ~bought & (ev[r, :, 4] == 1)
        positive = unpaid & (tr[r, :, 7] > 0)
        if r == 6:
            reply = (z["coin"] < 0.5).astype(int)
        elif z["q"].argmin() == z["good"]:
            reply = (cache[:, 3] < cache[:, 2]).astype(int)
        else:
            reply = m ^ (z["coin"] < 1 / 3)
        assert np.array_equal(reply[bought], ev[r, bought, 1])
        true_net = cache[idx, m] - cache[idx, reply] - tr[r, :, 2]
        prefix = PATHS[r] + "_"
        for k, v in dict(
            extra=bought.sum() - 1,
            actual_mistakes=(bought & (reply != z["target"][:, int(z["field"])])).sum(),
            positive=positive.sum(),
            not_profitable=(positive & (true_net <= 0)).sum(),
            reinstated=(
                positive
                & (tr[r, :, 4] <= 0)
                & (np.r_[tr[r, 1:, 4], z["states"][r, -1, 0, -4]] > 0)
            ).sum(),
            reopening=(
                (idx > first)
                & positive
                & (tr[r, :, 4] <= 0)
                & (np.r_[tr[r, 1:, 4], z["states"][r, -1, 0, -4]] > 0)
            ).sum(),
            negative=(bought & (tr[r, :, 7] < 0)).sum(),
        ).items():
            info[prefix + k] = int(v)
    # Check the exact normalization used by the learner on paid probes.
    np.testing.assert_allclose(
        tr[6, bought, 6],
        (true_net[bought] + tr[6, bought, 2]) / (z["gap"][bought] + EPS),
    )
    return info


if __name__ == "__main__":
    rows = []
    for seed in JOBS:
        with np.load(f"raw/life{seed}.npz", allow_pickle=False) as f:
            rows.append(extract(seed, dict(f)))
    table("evidence.csv", rows)
    d = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    idx = rng(2610000, 315).integers(30, size=(5000, 30))
    stats = {
        k: [
            float(v.mean()),
            float(np.median(v)),
            float(v.min()),
            float(v.max()),
            float(v.sum()),
        ]
        for k, v in d.items()
        if k != "seed"
    }
    stats["columns"] = ["mean", "median", "min", "max", "sum"]
    stats["G_delta_interval"] = np.percentile(
        d["G_delta"][idx].mean(1), [2.5, 97.5]
    ).tolist()
    stats["G_worse"] = int((d["G_delta"] > 0).sum())
    write("diagnostics.json", json.dumps(stats, indent=2, allow_nan=False) + "\n")
    for k, v in stats.items():
        print(k, v)
