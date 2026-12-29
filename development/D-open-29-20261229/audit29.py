"""Reconstruct choices, exposure, costs and full memory from observed logs."""

import json
from pathlib import Path
import numpy as np
from agent29 import (
    JOBS,
    PATHS,
    METHODS,
    base,
    N,
    UNIT,
    BUDGET,
    features,
    predict,
    inputs,
    bellman,
    Controller,
    unrelated,
)
from memory29 import Memory, rebuild, Router
from audit26 import table, write
from measure29 import per, report


def replay(seed, z):
    a, old, _ = base(seed)
    nets = []
    for k in range(2):
        w, g, p = rebuild(z, k)
        V = bellman(g, p)
        np.testing.assert_array_equal(z[f"future{k}"], V[-1])
        nets.append((w, V))
    d = z["traindata"]
    delta = d[:, 6] - d[:, 7]
    h = np.where(d[:, 1] < d[:, 0], delta, 0.0)
    paid = np.where(d[:, 5] < d[:, 4], delta, 0.0)
    np.testing.assert_array_equal(
        z["trainlabels"], np.stack([h, paid - h], axis=1) / (0.02 + d[:, 3, None])
    )
    assert set(z["trainwords"]) != set(z["words"])
    for t, rec in enumerate(z["trainrecords"]):
        if t % N == 0:
            b = base(seed)[0]
        q, err, u, v, e, f = rec[:6]
        assert b.choose(int(q), u, v) == tuple(z["trainrows"][t])
        b.observe([float(e), float(f)], float(err))
        if t % N == N - 1:
            np.testing.assert_array_equal(b.maps, z[f"train{t//N}maps"])
    cut = int(z["cut"])
    np.testing.assert_array_equal(z["data"][2], z["data"][3])
    np.testing.assert_array_equal(z["events"][2, :cut], z["events"][3, :cut])
    np.testing.assert_array_equal(z["twins"][:, 1, :4], z["twins"][:, 2, :4])
    np.testing.assert_array_equal(z["paired"][:, 1, :, 0], z["paired"][:, 2, :, 0])
    np.testing.assert_array_equal(z["twins"][:, 1, 8:], z["twins"][:, 2, 9:7:-1])
    for i, triplet in enumerate(z["twins"]):
        for j, v in enumerate(triplet):
            for k, (w, V) in enumerate(nets):
                ctl = Controller(w, V, z["trust"])
                ans = ctl.choose(v[:2], v[2], v[3], int(z["good"]), 1, lambda: v[4:6])
                assert ans[:2] == tuple(z["paired"][i, j, k])
    groups = [
        [
            Controller(*nets[int(name == "shuffle")], z["trust"], name)
            for name in METHODS
        ]
        for _ in PATHS
    ]
    for t, rec in enumerate(z["records"]):
        if t == 64 and seed == JOBS[0]:
            m = Memory(Router(z["words"].tolist(), a), *rebuild(z), z["trust"])
            m.control = groups[0][0]
            write("session.json", json.dumps(m.state(), allow_nan=False) + "\n")
            m = Memory.saved()
            a = m.router.agent
            groups[0][0] = m.control
        q, err, u, v, e, f = rec[:6]
        move = a.choose(int(q), u, v)
        assert move == tuple(z["rows"][t]) and move[0] != move[1]
        offer = z["offers"][t]
        channel, price = map(int, offer[:2])
        legacy = predict(old, inputs(features(a), channel))[1]
        assert legacy == rec[6 + channel]
        for r, group in enumerate(groups):
            data = z["data"][r, t]
            for k, ctl in enumerate(group):

                def query():
                    assert z["events"][r, t, k, 0] == 1
                    return (
                        data[4:6]
                        if channel == z["channels"][r, t]
                        else unrelated(z["bank"], offer)
                    )

                before = ctl.trust.copy()
                result = ctl.choose(
                    data[:2], data[2], data[3], channel, price, query, legacy
                )
                assert result[:3] == tuple(z["events"][r, t, k])
                if k == 0:
                    assert (*before, *result[3:]) == tuple(z["traces"][r, t])
                    assert result[0] == int(
                        result[2] + result[0] * price >= price
                        and result[4] > UNIT * price + result[5]
                    )
                assert 0 <= ctl.left <= BUDGET
                ctl.observe(data[6:8])
        a.observe([float(e), float(f)], float(err))
    np.testing.assert_array_equal(a.maps, z["endmaps"])
    np.testing.assert_array_equal(a.born, z["endborn"])


def main():
    assert Path("summary.json").read_text() == report()
    lives, arms = [], []
    for seed in JOBS:
        with np.load(f"raw/life{seed}.npz", allow_pickle=False) as archive:
            z = dict(archive)
        replay(seed, z)
        p = per(z)
        lives.append(
            dict(
                seed=seed,
                cut=int(z["cut"]),
                maps=p["maps"],
                eligible=p["eligible"],
                good=int(z["good"]),
                train_units=z["trainoffers"][:, 1].sum(),
                **{
                    k: p[k][0]
                    for k in (
                        "reuse",
                        "ask",
                        "false",
                        "correct",
                        "balanced",
                        "balance",
                        "post_checks",
                        "recovery",
                    )
                },
                shuffle=p["balanced"][1],
            )
        )
        for k, method in enumerate(METHODS):
            arms.append(
                dict(
                    seed=seed,
                    method=method,
                    **{
                        j: p[j][k]
                        for j in (
                            "primary",
                            "balance",
                            "late",
                            "post",
                            "post_checks",
                            "recovery",
                        )
                    },
                    **{
                        f"{path}_{j}": p[j][i, k]
                        for i, path in enumerate(PATHS)
                        for j in ("path", "mse", "spent", "purchases")
                    },
                )
            )
    table("lives.csv", lives)
    table("arms.csv", arms)
    print(
        "verified",
        len(lives),
        "lives",
        len(arms) * N * len(PATHS),
        "decisions",
        sum(r["train_units"] for r in lives),
        "training units",
    )


if __name__ == "__main__":
    main()
