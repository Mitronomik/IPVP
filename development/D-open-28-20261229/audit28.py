"""Reconstruct choices from the two observed responses without clean outcomes."""

import json
from pathlib import Path
import numpy as np
from agent28 import (
    JOBS,
    METHODS,
    PRICES,
    BUDGET,
    MARGIN,
    UNIT,
    features,
    inputs,
    predict,
    load,
    damage,
    routes,
    Policy,
)
from memory28 import Memory
from measure28 import report, per, costs
from trials28 import unrelated
from audit26 import table, write


def training(seed, z):
    rows = z["trainrows"]
    assert len(rows) == 1920 and np.all(rows[:, 0] != rows[:, 1])
    record = z["trainrecords"]
    d = record[:, 7] - record[:, 8]
    np.testing.assert_array_equal(z["trainlabels"][:, 0], d >= MARGIN)
    np.testing.assert_array_equal(
        z["trainlabels"][:, 1], np.where(record[:, 6] < record[:, 5], d, 0)
    )
    for i, rec in enumerate(record):
        if i % 480 == 0:
            a = routes(seed)[0]
        _, q, b, u, v, _, _, x, y = rec
        assert tuple(rows[i]) == a.choose(int(q), u, v)
        a.observe([float(x), float(y)], float(b))
        if i % 480 == 479:
            np.testing.assert_array_equal(a.maps, z[f"train{i//480}maps"])


def check(seed, z):
    c = z["cuts"]
    n = len(z["obs"])
    assert set(z["trainwords"]) != set(z["words"])
    assert np.all(z["obs"][c[3] : c[4], 1] != z["h"])
    for k in ("rows", "events"):
        for r in range(1, 5):
            np.testing.assert_array_equal(z[k][0, : c[4]], z[k][r, : c[4]])
        stop = c[4] + int(z["L"]) + int(k == "rows")
        np.testing.assert_array_equal(z[k][0, :stop], z[k][1, :stop])
    # At the first differing layout only the pre-validation purchase must match.
    i = c[4] + int(z["L"])
    np.testing.assert_array_equal(z["events"][0, i, :, 0], z["events"][1, i, :, 0])
    _, bought, units, _, _ = costs(z)
    assert np.all(units.sum(1) <= BUDGET + 1e-8)
    for channel in (0, 1):
        for price in PRICES:
            mask = (z["offers"][:, 0] == channel) & (z["offers"][:, 1] == price)
            np.testing.assert_allclose(
                bought[:, mask, 0].sum(1), bought[:, mask, 7].sum(1), atol=1e-10
            )
    nets = [load(z, f"net{k}_") for k in range(3)]
    for r in range(6):
        group = list(routes(seed))
        policy = Policy(nets[0])
        fs = []
        calls = []
        for t, (_, _, q, b, u, v) in enumerate(z["obs"]):
            if seed == JOBS[0] and r == 0 and t == c[1]:
                m = Memory(z["words"].tolist(), group[0], policy)
                write("session.json", json.dumps(m.state(), allow_nan=False) + "\n")
                m = Memory.saved()
                group[0], policy = m.agent, m.policy
            if r == 4 and t == c[4]:
                for k, a in enumerate(group):
                    (group[k], _), row = damage(a, z["layouts"][2], int(z["h"]))
                    assert row == z[f"fault{k}"]
            for k, a in enumerate(group):
                move = a.choose(int(q), u, v)
                assert move == tuple(z["rows"][r, t, k]) and move[0] != move[1]
                ids = z["layouts"][z["worlds"][r, t], list(move[:2])]
                if k == 0:
                    f = features(a)
                    fs.append(f)
                    o = z["offers"][t]

                    def service():
                        calls.append(t)
                        if o[0] == z["good"]:
                            return z["ledger"][t, ids, 2]
                        return unrelated(z["bank"], o)

                    second, paid, _, _ = policy.choose(f, int(o[0]), int(o[1]), service)
                    assert tuple(z["events"][r, t, 0]) == (paid, second)
                    assert policy.left >= 0
                a.observe(z["ledger"][t, ids, 0].tolist(), float(b))
        np.testing.assert_array_equal(calls, np.flatnonzero(bought[r, :, 0]))
        assert policy.left == BUDGET - units[r, :, 0].sum()
        for k, a in enumerate(group):
            np.testing.assert_array_equal(a.maps, z[f"end{r}_{k}maps"])
            np.testing.assert_array_equal(a.born, z[f"end{r}_{k}born"])
        f = np.array(fs)
        for k, net in enumerate(nets):
            pred = predict(net, inputs(f, z["offers"][:, 0], k == 2))
            np.testing.assert_array_equal(pred, z["pred"][r, k])
        for channel in (0, 1):
            pred = predict(nets[0], inputs(f, np.full(n, channel)))
            np.testing.assert_array_equal(pred, z["rates"][r, channel])
        budget = np.zeros(len(METHODS), int)
        for t, (channel, price, *_) in enumerate(z["offers"]):
            pred = z["pred"][r, :, t, 1]
            wish = [
                pred[0] > price * UNIT,
                False,
                True,
                pred[0] > UNIT,
                pred[1] > price * UNIT,
                pred[2] > price * UNIT,
                f[t, 0] and price == 1 and channel == z["trainavg"].argmax(),
                False,
                False,
                False,
                False,
                pred[0] > price * UNIT,
            ]
            paid = np.asarray(wish, dtype=bool) & (budget + price <= BUDGET)
            budget += paid * price
            np.testing.assert_array_equal(paid, z["events"][r, t, :, 0])
            ids = z["layouts"][z["worlds"][r, t], z["rows"][r, t, 0, :2]]
            real = z["ledger"][t, ids, 2]
            sham = unrelated(z["bank"], z["offers"][t])
            if channel != z["good"]:
                real, sham = sham, real
            second = paid & (real[1] < real[0])
            second[11] = paid[11] and sham[1] < sham[0]
            vals = z["ledger"][t, ids, 3]
            second[10] = vals[1] < vals[0]
            np.testing.assert_array_equal(second, z["events"][r, t, :, 1])


def main():
    assert Path("summary.json").read_text() == report()
    lives, arms = [], []
    for seed in JOBS:
        with np.load(f"raw/life{seed}.npz", allow_pickle=False) as archive:
            z = dict(archive)
        training(seed, z)
        check(seed, z)
        p = per(z)
        lives.append(
            dict(
                seed=seed,
                n=len(z["obs"]),
                good=int(z["good"]),
                train_units=z["trainoffers"][:, 1].sum(),
                **{
                    k: p[k]
                    for k in (
                        "positive",
                        "auc",
                        "brier",
                        "base_brier",
                        "ece",
                        "true_buy",
                        "false_buy",
                        "noise_buy",
                        "growth",
                        "useful",
                    )
                },
                **{f"want{price}": p["wish"][j] for j, price in enumerate(PRICES)},
            )
        )
        for k, method in enumerate(METHODS):
            arms.append(
                dict(
                    seed=seed,
                    method=method,
                    **{
                        v: p[v][k]
                        for v in ("J", "mse", "checks", "spend", "stable", "back")
                    },
                )
            )
    table("lives.csv", lives)
    table("arms.csv", arms)
    print(
        "verified",
        len(lives),
        "lives",
        sum(r["n"] for r in lives) * 6,
        "offers",
        sum(r["train_units"] for r in lives),
        "training units",
    )


if __name__ == "__main__":
    main()
