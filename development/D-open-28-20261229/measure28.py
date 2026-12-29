"""Registered scoring of forecast risk, purchases, net losses and preservation."""

import json
from pathlib import Path
import numpy as np
from agent28 import JOBS, SEEDS, METHODS, PRICES, BUDGET, MARGIN, UNIT, known, rng
from trials28 import unrelated


def auc(y, score):
    if not y.any() or y.all():
        return 0.5
    no = np.sort(score[~y])
    a, b = [np.searchsorted(no, score[y], side=side) for side in ("left", "right")]
    return float((a + b).mean() / (2 * len(no)))


def calibration(y, p):
    bins = np.minimum(9, (10 * p).astype(int))
    return float(
        np.abs(np.bincount(bins.ravel(), weights=(p - y).ravel(), minlength=10)).sum()
        / y.size
    )


def address(z, k):
    addr = z["rows"][:, :, k, :2]
    return z["layouts"][z["worlds"][:, :, None], addr]


def matched(offers, paid):
    prob = np.zeros_like(paid, dtype=float)
    for channel in range(2):
        for price in PRICES:
            mask = (offers[:, 0] == channel) & (offers[:, 1] == price)
            if mask.any():
                prob[:, mask] = paid[:, mask].mean(1, keepdims=True)
    return prob


def costs(z):
    offers = z["offers"]
    n = len(offers)
    pair = z["ledger"][np.arange(n)[None, :, None], address(z, 0)]
    clean = pair[:, :, :, 1]
    bought = z["events"][:, :, :, 0].astype(float)
    choose = z["events"][:, :, :, 1].astype(float)
    bought[:, :, 7] = matched(offers, bought[:, :, 0])
    sham = np.array([unrelated(z["bank"], o) for o in offers])
    check = np.where(
        (offers[:, 0] == z["good"])[None, :, None], pair[:, :, :, 2], sham[None]
    )
    choose[:, :, 7] = bought[:, :, 7] * (check[:, :, 1] < check[:, :, 0])
    loss = clean[:, :, [0]] + choose * (clean[:, :, [1]] - clean[:, :, [0]])
    for k, j in ((8, 1), (9, 2)):
        loss[:, :, k] = z["ledger"][np.arange(n)[None, :], address(z, j)[:, :, 0], 1]
    assert np.isfinite(loss).all()
    units = bought * offers[None, :, 1, None]
    return clean, bought, units, loss, loss + UNIT * units


def per(z):
    clean, bought, units, loss, J = costs(z)
    c = z["cuts"]
    start, end = c[4:6]
    y = clean[:, :, 0] - clean[:, :, 1] >= MARGIN
    score = z["pred"][:, 0, :, 0]
    const = z["trainlabels"][:, 0].mean()
    good = int(z["good"])
    rates = z["rates"][:, good, :, 1, None] > UNIT * np.array(PRICES)
    cheap = rates[:, :, 0]
    ok = y.any() and (~y).any()
    o = dict(
        positive=y.mean(),
        valid=float(ok),
        auc=auc(y, score),
        brier=np.mean((score - y) ** 2),
        base_brier=np.mean((const - y) ** 2),
        ece=calibration(y, score),
        wish=rates.mean((0, 1)),
        true_buy=cheap[y].mean() if ok else 0.0,
        false_buy=cheap[~y].mean() if ok else 0.0,
        noise_buy=(z["rates"][:, 1 - good, :, 1] > UNIT).mean(),
        J=J.mean((0, 1)),
        mse=loss.mean((0, 1)),
        spend=units.sum(1).mean(0),
        checks=bought.sum(1).mean(0),
        path=J.mean(1),
        stable=J[5].mean(0),
        back=J[0, end : end + 24].mean(0),
        bounded=float(units.sum(1).max() <= BUDGET + 1e-8),
        growth=float(len(z["end5_0maps"]) > 1),
        useful=0.0,
        bought_price=np.array(
            [bought[:, z["offers"][:, 1] == price, 0].sum() for price in PRICES]
        ),
        bought_channel=np.array(
            [bought[:, z["offers"][:, 0] == idx, 0].sum() for idx in (good, 1 - good)]
        ),
    )
    for j, m in enumerate(z["C0maps"]):
        active = z["rows"][0, end - 24 : end, 0, 2] == j
        right = address(z, 0)[0, end - 24 : end, 0] == z["obs"][end - 24 : end, 1]
        correct = known(m) & (z["layouts"][3, m.argmax(1)] == np.arange(6))
        if (
            z["C0born"][j] >= start
            and correct.sum() >= 5
            and (active & right).sum() >= 12
        ):
            o["useful"] = 1.0
    return o


def stats(items, seed):
    m = {k: np.stack([i[k] for i in items]) for k in items[0]}
    out = {k: v.mean(0).tolist() for k, v in m.items()}
    for k in ("bought_price", "bought_channel"):
        out[k] = m[k].sum(0).tolist()
    idx = rng(seed, 287).integers(len(items), size=(5000, len(items)))

    def delta(a, b):
        d = b - a
        return dict(
            relative=float(1 - a.mean() / b.mean()) if b.mean() else 0.0,
            diff=float(d.mean()),
            ci=np.quantile(d[idx].mean(1), [0.025, 0.975]).tolist(),
        )

    out["risk"] = delta(m["brier"], m["base_brier"])
    out["vs"] = {
        name: delta(m["J"][:, 0], m["J"][:, k]) for k, name in enumerate(METHODS) if k
    }
    out["buyers"] = int((m["checks"][:, 0] > 0).sum())

    def win(k, cut=0.02):
        return out["vs"][k]["relative"] >= cut and out["vs"][k]["ci"][0] > 0

    low, _, high = out["wish"]
    out["criteria"] = dict(
        risk=bool(
            m["valid"].all()
            and out["auc"] >= 0.75
            and out["risk"]["relative"] >= 0.1
            and out["risk"]["ci"][0] > 0
            and out["ece"] <= 0.05
        ),
        selective=out["true_buy"] - out["false_buy"] >= 0.20
        and out["true_buy"] >= 0.30
        and out["noise_buy"] <= 0.05
        and high <= 0.7 * low
        and low - high >= 0.01
        and out["buyers"] >= 0.8 * len(items),
        utility=win("v18", 0.05)
        and all(win(k) for k in ("always", "matched", "shuffle", "source", "blind"))
        and out["J"][0] <= 1.05 * min(out["J"][k] for k in (6, 8, 9)),
        preserve=bool(
            m["bounded"].all()
            and out["stable"][0] <= out["stable"][1] + 0.001
            and out["back"][0] <= out["back"][1] + 0.002
        ),
    )
    # All variants on the same v18 trajectory share every map by construction.
    out["extended"] = all(out["criteria"].values()) and win("fit48")
    return out


def data(folder=Path("raw")):
    items = []
    for seed in JOBS:
        with np.load(folder / f"life{seed}.npz", allow_pickle=False) as z:
            items.append(per(dict(z)))
    return items


def report(folder=Path("raw")):
    items = data(folder)
    out = {s: stats(items[i * 10 : i * 10 + 10], s) for i, s in enumerate(SEEDS)}
    out["pooled"] = stats(items, 28)
    return json.dumps(out, indent=2, allow_nan=False) + "\n"


if __name__ == "__main__":
    with open("summary.json", "x") as f:
        f.write(report())
