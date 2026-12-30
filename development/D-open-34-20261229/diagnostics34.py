"""Exploratory post-registration checks. No change to weights or decisions."""

import json
import numpy as np
from agent34 import JOBS, Sample, values, load, pick
from measure34 import per
from audit26 import table, write


def extract(seed, z):
    p = per(z)
    t = int(z["start"])
    c, d, e = z["cuts"]
    new = 1 - int(z["role"])
    s = z["events"][2]
    selected = s[d : d + 48, :, 6]

    def first(k):
        x = np.flatnonzero(selected[:, k] == new)
        return int(x[0]) + 1 if len(x) else -1

    row = dict(
        seed=seed,
        first=first(0),
        window_first=first(7),
        pair_start=t,
        focus=p["S_focus"][0],
        old_focus=p["S_focus"][1],
        window_focus=p["S_focus"][7],
        old_cycle=p["S_cycle"][1],
        cycle=p["S_cycle"][0],
        window_cycle=p["S_cycle"][7],
        gain=p["fork"][2],
        more=p["fork"][1],
        against=p["primary"][1] - p["primary"][0],
        comparison=p["primary"][7] - p["primary"][0],
        alt=p["match_J"] - p["primary"][0],
        n=0,
        disagreement=-1,
        correct=-1,
        different=-1,
        midpoint=0,
        returned=0,
    )
    if t >= 0:
        row["disagreement"] = int(s[t, 0, 1] != z["tapes"][2, t, 0])
        row["correct"] = int(s[t, 0, 1] == z["target"][t])
        row["different"] = int((z["twin"][:, 6] != s[t + 1 : t + 49, 0, 6]).sum())
    x = z["events"][8, :, 0, 6]
    row["midpoint"] = int((x[d:e] == new).sum() >= 2)
    row["returned"] = int((x[e:] == 1 - new).sum() >= 2)
    row["n"] = int((x[d:e] >= 0).sum())
    w = load(z, "search")
    for mode in ("search", "blind", "myopic"):
        a = Sample()
        a.rows = [[0, 3], [0, 3] * 6]
        a.age = [4, 4]
        score, now, info, err = values(w, a, np.array([0.48, 0.48]), mode, 0.25, 0.01)
        row[mode + "_difference"] = score[0] - score[1]
        row[mode + "_now"] = now[0] - now[1]
        row[mode + "_info"] = info[0] - info[1]
        row[mode + "_skip"] = int(pick(score, 0) < 0)
    return row


if __name__ == "__main__":
    rows = []
    for seed in JOBS:
        with np.load(f"raw/life{seed}.npz", allow_pickle=False) as f:
            rows.append(extract(seed, dict(f)))
    table("evidence.csv", rows)
    d = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    stats = {}
    for k in ("first", "window_first"):
        x = d[k][d[k] > 0]
        stats[k] = [len(x), float(np.median(x))]
    for k in (
        "against",
        "comparison",
        "alt",
        "search_difference",
        "search_now",
        "search_info",
        "blind_difference",
        "blind_now",
        "blind_info",
        "myopic_difference",
    ):
        stats[k] = [int((d[k] > 1e-12).sum()), float(d[k].mean())]
    for k in ("search_skip", "blind_skip", "myopic_skip", "midpoint", "returned"):
        stats[k] = int(d[k].sum())
    stats["both"] = int((d["midpoint"] * d["returned"]).sum())
    for mode in ("old", "window"):
        mask = (d["focus"] * d[mode + "_focus"]) > 0
        stats[mode + "_overlap"] = [
            int(mask.sum()),
            int(d["cycle"][mask].sum()),
            int(d[mode + "_cycle"][mask].sum()),
        ]
    for i in [0, 1]:
        mask = d["disagreement"] == i
        stats["fork_disagreement_" + str(i)] = dict(
            n=int(mask.sum()),
            correct=int(d["correct"][mask].sum()),
            changed=int((d["different"][mask] > 0).sum()),
            cycles=int(d["cycle"][mask].sum()),
            gain=float(d["gain"][mask].sum()),
            extra=int(d["more"][mask].sum()),
        )
    print(stats)
    write("diagnostics.json", json.dumps(stats, indent=2, allow_nan=False) + "\n")
