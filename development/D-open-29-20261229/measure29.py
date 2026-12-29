"""Registered life-level inference. The two hidden continuations have equal weight."""

import json
from pathlib import Path
import numpy as np
from agent29 import JOBS, SEEDS, METHODS, BUDGET, UNIT, rng


def diagnostic(z):
    twins = z["twins"]
    event = z["paired"]
    same = np.array_equal(twins[:, 1, :4], twins[:, 2, :4]) and np.array_equal(
        event[:, 1, :, 0], event[:, 2, :, 0]
    )
    use = (twins[:, 0, 8] >= 0.02) & (twins[:, 0, 1] < twins[:, 0, 0])
    a = event[use] if use.any() else np.zeros((1, 3, 2, 2))
    reuse = ((a[:, 0, :, 0] == 0) & (a[:, 0, :, 1] == 1)).mean(0)
    extra = a[:, 1:, :, 0].mean((0, 1))
    false = a[:, 0, :, 0].mean(0)
    correct = (a[:, 1:, :, 1] == np.array([0, 1])[None, :, None]).mean((0, 1))
    return dict(
        eligible=int(use.sum()),
        same=float(same),
        reuse=reuse,
        ask=extra,
        false=false,
        correct=correct,
        balanced=(reuse + extra) / 2,
    )


def losses(z):
    paid, second, left = np.moveaxis(z["events"], -1, 0)
    cost = paid * z["offers"][None, :, 1, None].astype(int)
    np.testing.assert_array_equal(left, BUDGET - cost.cumsum(1))
    assert (
        left.min() >= 0
        and np.isin(second, [0, 1]).all()
        and np.isin(paid, [0, 1]).all()
    )
    loss = np.take_along_axis(z["data"][:, :, 8:], second, axis=2)
    return paid, second, left, cost, loss, loss + UNIT * cost


def per(z):
    out = diagnostic(z)
    paid, second, left, cost, loss, J = losses(z)
    cut = int(z["cut"])
    ending = paid[3, -64:]
    available = z["offers"][-64:, 0] == z["channels"][3, -64:]
    out.update(
        primary=J[:3].mean((0, 1)),
        path=J.mean(1),
        mse=loss.mean(1),
        purchases=paid.sum(1),
        spent=cost.sum(1),
        balance=left[0, cut - 1],
        reserve=(left[0, cut - 1] >= 20).astype(float),
        late=J[0, cut:].mean(0),
        early=J[1].mean(0),
        post=J[3, -64:].mean(0),
        recovery=ending[available].sum(0) / np.maximum(1, ending.sum(0)),
        post_checks=ending.sum(0),
        native=J[4].mean(0),
        maps=float(len(z["endmaps"])),
        budget=float(left.min() >= 0),
    )
    return out


def stats(items, seed):
    m = {k: np.stack([i[k] for i in items]) for k in items[0]}
    out = {k: v.mean(0).tolist() for k, v in m.items()}
    idx = rng(seed, 295).integers(len(items), size=(5000, len(items)))

    def diff(d):
        return dict(
            delta=float(d.mean()),
            ci=np.quantile(d[idx].mean(1), [0.025, 0.975]).tolist(),
        )

    def vs(key, k):
        x, y = m[key][:, 0], m[key][:, k]
        return dict(
            relative=float(1 - x.mean() / y.mean()) if y.mean() else 0.0, **diff(y - x)
        )

    out["vs"] = {name: vs("primary", k) for k, name in enumerate(METHODS) if k}
    out["vs_frozen_end"] = vs("post", 8)
    out["vs_myopic_late"] = vs("late", 1)
    out["vs_shuffle_actions"] = diff(m["balanced"][:, 0] - m["balanced"][:, 1])
    out["minimum_cases"] = int(m["eligible"].min())

    def win(name, cut=0.05):
        v = out["vs"][name]
        return v["relative"] >= cut and v["ci"][0] > 0

    a = out["vs_shuffle_actions"]
    b = out["vs_frozen_end"]
    out["criteria"] = dict(
        distinguish=bool(
            out["minimum_cases"] >= 50
            and m["same"].all()
            and out["reuse"][0] >= 0.75
            and out["ask"][0] >= 0.7
            and out["ask"][0] - out["false"][0] >= 0.5
            and out["correct"][0] >= 0.80
            and a["delta"] >= 0.1
            and a["ci"][0] > 0
        ),
        planning=bool(
            all(win(k) for k in ("myopic", "free", "fit", "v19", "shuffle"))
            and win("pace", 0.02)
            and out["reserve"][0] >= 0.8
            and out["vs_myopic_late"]["relative"] >= 0.10
            and out["early"][0] <= 1.05 * out["early"][1]
            and m["budget"].all()
        ),
        robustness=bool(
            b["relative"] >= 0.05
            and b["ci"][0] > 0
            and out["recovery"][0] >= 0.70
            and out["native"][0] <= 1.05 * out["native"][4]
        ),
    )
    return out


def report(folder=Path("raw")):
    items = []
    for seed in JOBS:
        with np.load(folder / f"life{seed}.npz", allow_pickle=False) as z:
            items.append(per(dict(z)))
    out = {s: stats(items[i * 10 : i * 10 + 10], s) for i, s in enumerate(SEEDS)}
    out["pooled"] = stats(items, 29)
    return json.dumps(out, indent=2, allow_nan=False) + "\n"


if __name__ == "__main__":
    with open("summary.json", "x") as f:
        f.write(report())
