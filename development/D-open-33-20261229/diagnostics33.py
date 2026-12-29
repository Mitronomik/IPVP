"""Exploratory: change channel exposure, holding number and timing of requests fixed."""

import json
import numpy as np
from agent33 import History, load, JOBS, N, predict
from audit26 import write, table
from measure33 import per


def evaluate(seed, z, r, how):
    c, d, e = z["cuts"]
    net = load(z, "verify")
    h = History()
    rank = []
    contrast = []
    visits = [0, 0]
    hits = [0, 0]
    seen = [0, 0]
    buys = []
    roles = z["states"][r, :, 1]
    ctx = z["ctx"]
    for t in range(N):
        ch, ans, _, _, _, _, extra, eligible = z["events"][r, t, 0]
        m, s0, s1 = z["tapes"][r, t, :3]
        k = int(ctx[t])
        bad = int(z["bad"])
        if t >= N - 96:
            # Score both contexts on the very same pre-decision state, even on skips.
            estimates = [predict(net, h.features(i)) for i in range(2)]
            error = estimates[bad][:, 1]
            j = int(roles[t])
            rank.append(
                float(error[j] < error[1 - j]) + 0.5 * float(error[j] == error[1 - j])
            )
            contrast.append([estimates[i][:, 0].mean() for i in (bad, 1 - bad)])
            if how == "active" and eligible:
                np.testing.assert_array_equal(
                    estimates[k][:, 1], z["traces"][r, t, 5:7]
                )
        j = int(max(ch, extra))
        if j >= 0:
            if how != "active":
                j = (seen[k] + int(how)) % 2
            seen[k] += 1
            reply = (s0, s1)[j]
            if t >= d:
                visits[int(j == roles[t])] += 1
                hits[j] += 1
                if k == bad:
                    buys.append(int(j == roles[t]))
        else:
            reply = m
        y = int(z["cache"][t, 1] < z["cache"][t, 0])
        h.update(k, int(m != y), j, int(reply != y))
    if how == "active":
        np.testing.assert_array_equal(h.vector(), z["snapshots"][r, -1, 0, -30:])
    x = np.mean(contrast, axis=0)
    return dict(
        seed=seed,
        path="F" if r == 1 else "S",
        history=how,
        rank=np.mean(rank),
        risk=x[0],
        safe=x[1],
        no_new=int(visits[1] == 0),
        only_one=int(min(hits) == 0),
        relevant_n=len(buys),
        relevant_hit=sum(buys),
        paid=sum(visits),
    )


if __name__ == "__main__":
    rows = []
    outcomes = []
    for seed in JOBS:
        with np.load(f"raw/life{seed}.npz", allow_pickle=False) as f:
            z = dict(f)
        p = per(z)
        outcomes.append(p["primary"])
        for r in (1, 2):
            for h in ("active", "0", "1"):
                rows.append(evaluate(seed, z, r, h))
    table("evidence.csv", rows)
    summary = {}
    for path in ("F", "S"):
        for how in ("active", "balanced"):
            selected = [
                r
                for r in rows
                if r["path"] == path and (r["history"] == "active") == (how == "active")
            ]
            summary[path + "_" + how] = {
                k: float(np.mean([r[k] for r in selected])) for k in list(rows[0])[3:]
            }
    a = np.stack(outcomes)
    summary["wins_vs_v23_random_rule"] = (
        (a[:, 0, None] < a[:, [1, 4, 6]]).sum(0).tolist()
    )
    write("diagnostics.json", json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(summary)
