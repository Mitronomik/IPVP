"""Exploratory post-score decomposition of latent risk, saturation and delay."""

from pathlib import Path
import json
import numpy as np
from agent30 import JOBS, N, PRICES, UNIT, PATHS, risk, sigmoid, describe
from audit26 import table, write


def paired(z, r, i, truth, x):
    w = z["snapshots"][r, i, 0]
    net = (w[:96].reshape(8, 12), w[96:108], w[108:120], w[120:121])
    rate = risk(net, x)
    q = float(sigmoid(w[121:123]).min())
    gain = (rate - q) * z["gap"][:, None]
    np.testing.assert_array_equal(gain > UNIT, z["checks"][r, i, 0])
    mask = z["gap"] >= 0.05
    a, b = rate[mask, truth], rate[mask, 1 - truth]
    result = dict(
        risk_gap=a.mean(),
        risk_enough=b.mean(),
        difference=(a - b).mean(),
        ranks=(a > b).mean() + 0.5 * (a == b).mean(),
        best_q=q,
    )
    for p in PRICES:
        ask = gain > p * UNIT
        result[f"balance{p}"] = 0.5 * (
            ask[mask, truth].mean() + (~ask[mask, 1 - truth]).mean()
        )
    return result


def main():
    rows, revision = [], []
    for seed in JOBS:
        with np.load(Path("raw") / f"life{seed}.npz") as f:
            z = dict(f)
        origin = int(z["field"])
        x = np.array(
            [
                [[describe(v[v[:, 0] >= 0])[1] for v in pair] for pair in o]
                for o in z["twins"]
            ]
        )
        for r, i, k, tag in (
            (0, 0, origin, "start"),
            (0, 3, origin, "stable"),
            (1, 1, 1 - origin, "D_pre"),
            (1, 2, 1 - origin, "D_mid"),
            (1, 3, 1 - origin, "D_end"),
            (4, 3, origin, "R_end"),
            (5, 3, 1 - origin, "O_end"),
        ):
            rows.append(
                dict(seed=seed, stage=tag, **paired(z, r, i, k, x[int(r == 5)]))
            )
        for r in (2, 3, 4, 5):
            name = PATHS[r]
            when = int(z["cut"] if r != 4 else z["back"])
            last = N - 64 if r == 4 else N - 96
            good = z["states"][r, when, 1]
            ch = z["events"][r, :, 0, 0]
            idx = np.flatnonzero(ch[when:] == good)
            delta = int(idx[0] + 1) if len(idx) else -1
            revision.append(
                dict(
                    seed=seed,
                    path=name,
                    at=when,
                    latency=delta,
                    ever=int(delta > 0),
                    by64=int(0 < delta <= 64),
                    before=int((ch[:when] == good).sum()),
                    final_good=int((ch[last:] == good).sum()),
                    final_all=int((ch[last:] >= 0).sum()),
                    end_money=z["events"][r, -1, 0, 2],
                    wrong_before_first=int(
                        (
                            ch[when : when + delta - 1 if delta > 0 else N] == 1 - good
                        ).sum()
                    ),
                )
            )
    table("risk.csv", rows)
    table("recovery.csv", revision)
    out = {}
    for tag in dict.fromkeys(r["stage"] for r in rows):
        a = [r for r in rows if r["stage"] == tag]
        out[tag] = {k: float(np.mean([r[k] for r in a])) for k in list(rows[0])[2:]}
        out[tag]["correct_direction"] = sum(int(r["difference"] > 0) for r in a)
    for name in "SBRO":
        a = [r for r in revision if r["path"] == name]
        out[name] = {
            k: int(sum(r[k] for r in a))
            for k in ("ever", "by64", "final_good", "final_all")
        }
        lag = [r["latency"] for r in a if r["latency"] > 0]
        out[name].update(
            median_conditional=float(np.median(lag)) if lag else None,
            idle=sum(r["final_all"] == 0 for r in a),
            idle_money=sum(int(r["final_all"] == 0 and r["end_money"] > 0) for r in a),
        )
    write("diagnostics.json", json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
