"""Preregistered scoring. Independent unit is a life."""

import json
from pathlib import Path
import numpy as np
from agent30 import N, SEEDS, JOBS, METHODS, UNIT, BUDGET, rng


def costs(z):
    ch, answer, left = np.moveaxis(z["events"].astype(int), -1, 0)
    paid = ch >= 0
    units = paid * z["price"][None, :, None]
    np.testing.assert_array_equal(left, BUDGET - units.cumsum(1))
    assert left.min() >= 0 and np.isin(answer, [0, 1]).all()
    cache = z["cache"][np.arange(N)[None, :], z["states"][:, :, 0]]
    loss = np.take_along_axis(cache[:, :, 4:], answer, axis=2)
    return ch, units, loss, loss + UNIT * units


def per(z):
    ch, units, loss, J = costs(z)
    mask = z["gap"] >= 0.05
    field = int(z["field"])
    good = int(z["good"])
    cut = int(z["cut"])
    out = dict(
        eligible=int(mask.sum()),
        primary=J[1:4].mean((0, 1)),
        path=J.mean(1),
        mse=loss.mean(1),
        checks=(ch >= 0).sum(1),
        spent=units.sum(1),
        unused=BUDGET - units.sum(1),
        bad_spend=(units * (ch != z["states"][:, :, 1, None])).sum(1),
        stable=J[0].mean(0),
        last=np.stack([a[-(64 if i == 4 else 96) :].mean(0) for i, a in enumerate(J)]),
        maps=len(z["endmaps"]),
    )

    def diagnostic(r, i, key):
        choices = z["checks"][r, i][:, mask, :]
        if not mask.any():
            return np.zeros((3, choices.shape[0]))
        yes = choices[:, :, key].mean(1)
        no = 1.0 - choices[:, :, 1 - key].mean(1)
        return np.stack((yes, no, (yes + no) / 2))

    out["before"] = diagnostic(0, 0, field)
    out["flipped"] = diagnostic(1, 1, 1 - field)
    out["after"] = diagnostic(1, 3, 1 - field)
    out["returned"] = diagnostic(4, 3, field)
    out["transfer"] = diagnostic(5, 3, 1 - field)
    out["D"] = out["last"][1]
    out["S"] = out["last"][2]
    out["B"] = out["last"][3]
    for i, key in ((2, "S"), (3, "B"), (4, "R"), (5, "O")):
        target = good if i == 4 else 1 - good
        start = int(z["back"]) if i == 4 else cut
        pre = ch[i, :start]
        late = ch[i, -(64 if i == 4 else 96) :]
        total = (late >= 0).sum(0)
        useful = (late == target).sum(0)
        ignored = ((pre == 1 - target).sum(0) >= 3) & ((pre == target).sum(0) == 0)
        tried = (ch[i, start : start + 64] == target).any(0)
        out[key + "_share"] = useful / np.maximum(1, total)
        out[key + "_n"] = total
        out[key + "_useful"] = useful
        out[key + "_idle"] = (total == 0).astype(float)
        out[key + "_ignored"] = ignored.astype(float)
        out[key + "_tried"] = tried.astype(float)
        out[key + "_revisit"] = (ignored & tried).astype(float)
        out[key + "_recovered"] = (ignored & tried & (useful >= 3)).astype(float)
    return out


def stats(items, seed):
    m = {k: np.stack([i[k] for i in items]) for k in items[0]}
    out = {k: v.mean(0).tolist() for k, v in m.items()}
    idx = rng(seed, 309).integers(len(items), size=(5000, len(items)))

    def diff(a, b):
        d = a - b
        return dict(
            delta=float(d.mean()),
            ci=np.quantile(d[idx].mean(1), [0.025, 0.975]).tolist(),
        )

    def vs(key, k):
        x, y = m[key][:, 0], m[key][:, k]
        return dict(
            relative=float(1 - x.mean() / y.mean()) if y.mean() else 0.0, **diff(y, x)
        )

    out["vs"] = {name: vs("primary", k) for k, name in enumerate(METHODS) if k}
    for key, k in (("stable", 4), ("D", 2), ("S", 3)):
        out[key + "_vs"] = vs(key, k)
    out["min_pairs"] = int(m["eligible"].min())
    out["vs_blind"] = diff(m["before"][:, 2, 0], m["before"][:, 2, 3])
    out["vs_shuffle"] = diff(m["before"][:, 2, 0], m["before"][:, 2, 4])
    out["improvement"] = diff(m["after"][:, 2, 0], m["flipped"][:, 2, 0])
    out["vs_lock"] = diff(m["after"][:, 2, 0], m["after"][:, 2, 2])

    def win(d):
        return d["relative"] >= 0.05 and d["ci"][0] > 0

    def higher(key, cut):
        return out[key]["delta"] >= cut and out[key]["ci"][0] > 0

    out["criteria"] = dict(
        independence=out["min_pairs"] >= 50
        and min(out["before"][i][0] for i in (0, 1)) >= 0.75
        and higher("vs_blind", 0.15)
        and higher("vs_shuffle", 0.15)
        and win(out["stable_vs"]),
        revision=out["after"][2][0] >= 0.75
        and higher("improvement", 0.2)
        and higher("vs_lock", 0.15)
        and win(out["D_vs"])
        and out["returned"][2][0] >= 0.70,
        sources=all(
            out[k + "_share"][0] >= 0.70 and out[k + "_recovered"][0] >= 0.70
            for k in ("S", "B")
        )
        and win(out["S_vs"])
        and out["R_share"][0] >= 0.60
        and out["bad_spend"][0][0] <= 12
        and out["stable"][0] <= 1.05 * out["stable"][1],
        utility=all(
            win(out["vs"][name]) for name in ("fixed", "blind", "shuffle", "tie")
        )
        and out["primary"][0] <= 1.05 * out["primary"][-1]
        and out["transfer"][2][0] >= 0.70,
    )
    return out


def report(folder=Path("raw")):
    items = []
    for seed in JOBS:
        with np.load(folder / f"life{seed}.npz", allow_pickle=False) as z:
            items.append(per(dict(z)))
    out = {s: stats(items[i * 10 : i * 10 + 10], s) for i, s in enumerate(SEEDS)}
    out["pooled"] = stats(items, 30)
    return json.dumps(out, indent=2, allow_nan=False) + "\n"


if __name__ == "__main__":
    with open("summary.json", "x") as f:
        f.write(report())
