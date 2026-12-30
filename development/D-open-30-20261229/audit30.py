"""Audit matched archives and replay choices with paid responses only."""

import json
from pathlib import Path
import numpy as np
from agent30 import (
    JOBS,
    N,
    PATHS,
    METHODS,
    backbone,
    legacy,
    bundle_id,
    Strategy,
    load,
    logit,
    bellman,
    describe,
)
from trials30 import WIDTHS, pack_policy, states
from memory30 import Memory, Router
from measure30 import per, report
from audit26 import table, write


def verify_rows(rows, o):
    assert np.all(
        rows[:, :, 0].sum(1)
        == np.where(
            rows[:, :, 0].sum(1) > rows.shape[1] / 2,
            rows.shape[1] - WIDTHS[o][0],
            WIDTHS[o][0],
        )
    )
    for j in (1, 2):
        tags = rows[:, :, j]
        counts = np.stack([(tags == k).sum(1) for k in range(6)], axis=1)
        assert np.all(np.sort(counts, axis=1) == sorted(WIDTHS[o]))
        votes = np.stack(
            [((tags == k) & (rows[:, :, 0] == 1)).sum(1) for k in range(6)], axis=1
        )
        assert np.all((votes == 0) | (counts == votes))


def replay(seed, z):
    cut, back = int(z["cut"]), int(z["back"])
    assert set(z["trainwords"]) != set(z["words"])
    np.testing.assert_array_equal(
        z["states"], states(int(z["field"]), int(z["good"]), cut, back)
    )
    for k in ("events", "traces"):
        for r in range(1, 5):
            np.testing.assert_array_equal(z[k][r, :cut], z[k][0, :cut])
        np.testing.assert_array_equal(z[k][4, :back], z[k][3, :back])
        np.testing.assert_array_equal(
            z[k][4, back, :] if k == "traces" else z[k][4, back, :, 0],
            z[k][3, back, :] if k == "traces" else z[k][3, back, :, 0],
        )
    for k in ("rows", "alternate", "trows"):
        verify_rows(z[k], int(k == "alternate"))
    for o in (0, 1):
        a, b = z["twins"][o, :, :, : sum(WIDTHS[o])].transpose(1, 0, 2, 3)
        verify_rows(a, o)
        np.testing.assert_array_equal(a[:, :, [0, 2, 1]], b)
        major = a[:, :, 0].sum(1) > len(a[0]) / 2
        for j in (1, 2):
            votes = sum(
                ((a[:, :, j] == k) & (a[:, :, 0] == major[:, None])).any(1)
                for k in range(6)
            )
            assert np.all(votes == (3 if j == 1 else 5))
    np.testing.assert_array_equal(z["tdelayed"], z["tloss"].argmin(1))
    for t, rec in enumerate(z["trecords"]):
        if t % N == 0:
            b = backbone(seed)[0]
        q, err, u, v, e, f = rec[:6]
        assert b.choose(int(q), u, v) == tuple(z["tmoves"][t])
        b.observe([float(e), float(f)], float(err))
        major, x, counts = describe(z["trows"][t])
        assert (
            major == z["tm"][t]
            and np.array_equal(x, z["tx"][t])
            and np.array_equal(counts, z["tr"][t])
        )
        if t % N == N - 1:
            np.testing.assert_array_equal(b.maps, z[f"train{t//N}maps"])
            np.testing.assert_array_equal(b.born, z[f"train{t//N}born"])
    bundles = []
    for i in range(4):
        k = i if i < 3 else 0
        bundles.append(
            (
                load(z, f"net{k}_"),
                logit(z[f"q{k}"]),
                bellman(z[f"gains{i}"], z["tprice"]),
            )
        )
    old = (*legacy(seed)[:2], 1 - z["q0"])
    a = backbone(seed)[0]
    groups = [
        [Strategy(k, bundles[bundle_id(k)], z["prior"], old) for k in METHODS]
        for r in PATHS
    ]
    times = (0, cut, back, N)
    for t in range(N + 1):
        if t in times:
            for r, group in enumerate(groups):
                np.testing.assert_array_equal(
                    np.array([pack_policy(p) for p in group]),
                    z["snapshots"][r, times.index(t)],
                )
        if t == N:
            break
        if seed == JOBS[0] and t == 64:
            m = Memory(
                Router(z["words"].tolist(), a),
                groups[3][0].net,
                groups[3][0].q,
                z["gains0"],
                z["tprice"],
            )
            m.policy = groups[3][0]
            write("session.json", json.dumps(m.state(), allow_nan=False) + "\n")
            m = Memory.saved()
            a = m.router.agent
            groups[3][0] = m.policy
        q, err, u, v, e, f = z["records"][t, :6]
        move = a.choose(int(q), u, v)
        assert move == tuple(z["moves"][t]) and move[0] != move[1]
        a.observe([float(e), float(f)], float(err))
        descs = [describe(z[k][t]) for k in ("rows", "alternate")]
        for r, group in enumerate(groups):
            field, good = z["states"][r, t]
            rows = z["alternate" if r == 5 else "rows"][t]
            m, x, support = descs[int(r == 5)]
            minor = float((rows[:, 0] != m).mean())
            cache = z["cache"][t, field]
            for k, policy in enumerate(group):
                calls = []

                def service(j):
                    calls.append(j)
                    assert j == z["events"][r, t, k, 0]
                    if j == good:
                        return int(cache[3] < cache[2])
                    return 1 - m if z["coin"][t] < minor else m

                event, log = policy.choose(
                    (m, x, support), z["gap"][t], z["price"][t], service, minor
                )
                assert event == tuple(z["events"][r, t, k]) and len(calls) == int(
                    event[0] >= 0
                )
                if k == 0:
                    assert log == tuple(z["traces"][r, t])
                policy.observe(cache[:2])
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
                field=int(z["field"]),
                source=int(z["good"]),
                cut=int(z["cut"]),
                back=int(z["back"]),
                maps=p["maps"],
                pairs=p["eligible"],
                train_units=z["tprice"].sum(),
                ask=p["before"][0, 0],
                skip=p["before"][1, 0],
                **{
                    k: p[k][2, 0]
                    for k in ("before", "flipped", "after", "returned", "transfer")
                },
                **{k: p[k][0] for k in p if k.startswith(("S_", "B_", "R_", "O_"))},
            )
        )
        for k, name in enumerate(METHODS):
            arms.append(
                dict(
                    seed=seed,
                    method=name,
                    J=p["primary"][k],
                    **{
                        f"{path}_{j}": p[j][i, k]
                        for i, path in enumerate(PATHS)
                        for j in ("path", "last", "spent", "checks", "bad_spend")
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
        sum(r["pairs"] for r in lives),
        "pairs",
    )


if __name__ == "__main__":
    main()
