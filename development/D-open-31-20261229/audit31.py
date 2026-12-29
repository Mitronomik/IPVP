"""Reconstruct choices from the proposal bit, paid replies and delayed losses."""

import json
from pathlib import Path
import numpy as np
from agent31 import (
    PREV,
    JOBS,
    PATHS,
    METHODS,
    N,
    Policy,
    load,
    backbone,
    describe,
    bellman,
    UNIT,
)
from memory31 import Memory, Router
from trials31 import snapshot
from measure31 import per, report
from audit26 import table, write


def replay(seed, z):
    parent = seed - 100000
    with np.load(PREV / "raw" / f"life{parent}.npz", allow_pickle=False) as f:
        gain, prices = f["gains0"], f["tprice"]
        for i in range(4):
            np.testing.assert_array_equal(z[f"net{i}"], f[f"net0_{i}"])
        np.testing.assert_array_equal(f["q0"], z["q"])
        assert set(z["words"]) != set(f["trainwords"])
    V = bellman(gain, prices)
    cut, back = int(z["cut"]), int(z["back"])
    for key in ("events", "traces"):
        for i in range(1, len(PATHS)):
            np.testing.assert_array_equal(z[key][0, :cut], z[key][i, :cut])
        np.testing.assert_array_equal(z[key][1, :back], z[key][3, :back])
        np.testing.assert_array_equal(z[key][1, :, 5], z[key][6, :, 5])
    # Identical pre-decision beliefs for every fixed-knowledge control.
    fixed = z["traces"][:, :, :7, :2]
    assert (fixed == fixed[0:1, :, 0:1, :]).all()
    assert (
        z["fields"]
        == int(z["field"])
        ^ ((np.arange(len(PATHS))[:, None] == 5) & (np.arange(N) >= cut))
    ).all()
    a = backbone(parent)[0]
    a.seed = seed
    args = load(z, "net"), z["q"], load(z, "w"), V
    agents = [[Policy(m, *args) for m in METHODS] for r in PATHS]
    times = (0, cut, back, N)
    for t in range(N + 1):
        if t in times:
            for r, group in enumerate(agents):
                np.testing.assert_array_equal(
                    z["states"][r, times.index(t)],
                    np.array([snapshot(b) for b in group]),
                )
        if t == N:
            break
        if seed == JOBS[0] and t == 160:
            b = agents[3][0]
            m = Memory(Router(z["words"].tolist(), a), *args[:3], gain, prices)
            m.policy = b
            write("session.json", json.dumps(m.state(), allow_nan=False) + "\n")
            m = Memory.saved()
            a = m.router.agent
            agents[3][0] = m.policy
        key, err, u, v, e, f = z["records"][t, :6]
        assert a.choose(int(key), u, v) == tuple(z["moves"][t])
        a.observe([float(e), float(f)], float(err))
        desc = describe(z["rows"][t])
        price = int(z["price"][t])
        gap = z["gap"][t]
        for r, group in enumerate(agents):
            cache = z["cache"][t, z["fields"][r, t]]
            for k, b in enumerate(group):
                event = z["events"][r, t, k]
                calls = []

                def check(j):
                    assert j == event[0]
                    calls.append(j)
                    return int(event[1])

                feasible = price <= b.left
                result, log = b.choose(
                    desc, gap, price, check, lambda *_: bool(event[3])
                )
                assert tuple(event) == result and len(calls) == int(event[0] >= 0)
                if event[0] < 0:
                    assert event[1] == desc[0]
                p, q, c = log[:3]
                if t >= cut and (r in (1, 6) or (r == 3 and t < back)):
                    feasible = False
                if t >= cut and r == 2:
                    c = UNIT * price
                if t >= cut and r == 4:
                    p = 1 - p
                assert event[3] == int(feasible and (p - q) * gap > c)
                assert (*log, *b.observe(cache[:2])) == tuple(z["traces"][r, t, k])
    np.testing.assert_array_equal(a.maps, z["endmaps"])
    np.testing.assert_array_equal(a.born, z["endborn"])
    return prices.sum()


def main():
    items, lives, arms = [], [], []
    for seed in JOBS:
        with np.load(f"raw/life{seed}.npz", allow_pickle=False) as f:
            z = dict(f)
        train = replay(seed, z)
        p = per(z)
        items.append(p)
        lives.append(
            dict(
                seed=seed,
                cut=int(z["cut"]),
                back=int(z["back"]),
                maps=len(z["endmaps"]),
                train_units=train,
                U_delay=p["U_time"][0],
                M_delay=p["M_time"][0],
                R_detect=p["during"][0],
                R_late=p["late"][3, 0],
                **{name + "_J": p[name][0] for name in PATHS},
                **{PATHS[r] + "_fixed": p["fixed"][r, 0] for r in (1, 2, 4, 6)},
            )
        )
        for k, m in enumerate(METHODS):
            arms.append(
                dict(
                    seed=seed,
                    method=m,
                    primary=p["primary"][k],
                    four=p["four"][k],
                    **{
                        name + "_" + key: p[key][r, k]
                        for r, name in enumerate(PATHS)
                        for key in (
                            "path",
                            "mse",
                            "checks",
                            "spent",
                            "changes",
                            "opportunities",
                            "fixed",
                            "late",
                        )
                    },
                )
            )
    assert (
        json.dumps(report(items), indent=2, allow_nan=False) + "\n"
        == Path("summary.json").read_text()
    )
    table("lives.csv", lives)
    table("arms.csv", arms)
    print(
        "verified",
        len(lives),
        "lives",
        len(arms) * N * len(PATHS),
        "decisions",
        sum(row["train_units"] for row in lives),
        "prior training units",
    )


if __name__ == "__main__":
    main()
