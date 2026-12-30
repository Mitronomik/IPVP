"""Replay all nine methods with purchased observations only. Check agreement masks."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import numpy as np
from agent33 import JOBS, N, METHODS, PATHS, Review, Verifier, describe, load, backbone
from trials33 import args_for
from measure33 import per, report
from memory33 import Memory
from audit26 import write, table


def replay(seed):
    with np.load(f"raw/life{seed}.npz", allow_pickle=False) as f:
        z = dict(f)
    c, d, e = z["cuts"]
    for k in ("events", "traces", "tapes"):
        for r, t in ((0, c), (2, d), (3, e), (4, d), (7, c)):
            np.testing.assert_array_equal(z[k][r, :t], z[k][1, :t])
    args = args_for(seed, z)
    a = backbone(seed - 300000)[0]
    a.seed = seed
    net = load(z, "verify")
    agents = [
        [Verifier(name, Review("review", *args), net) for name in METHODS]
        for _ in PATHS
    ]
    times = (0, c, d, e, N)
    for t in range(N + 1):
        if t in times:
            for i, group in enumerate(agents):
                np.testing.assert_array_equal(
                    np.array([b.state() for b in group]),
                    z["snapshots"][i, times.index(t)],
                )
        if t == N:
            break
        if seed == JOBS[0] and t == 144:
            m = Memory.fresh(seed, z["words"].tolist())
            m.parent.router.agent = a
            m.parent.policy = agents[2][0].base
            m.policy = agents[2][0]
            write("session.json", json.dumps(m.state(), allow_nan=False) + "\n")
            m = Memory.saved()
            a = m.parent.router.agent
            agents[2][0] = m.policy
        key, err, u, v, l0, l1 = z["records"][t, :6]
        assert a.choose(int(key), u, v) == tuple(z["moves"][t])
        a.observe([float(l0), float(l1)], float(err))
        rows = z["rows"][t]
        descs = []
        for m in (0, 1):
            shown = rows.copy()
            shown[:, 0] ^= m
            desc = describe(shown)
            assert desc[0] == m and tuple(desc[2]) == (5, 5)
            descs.append(desc)
        np.testing.assert_array_equal(descs[0][1], descs[1][1])
        for r, group in enumerate(agents):
            majority = int(z["tapes"][r, t, 0])
            desc = descs[majority]
            for k, b in enumerate(group):
                rec = z["events"][r, t, k]
                ch, ans, left, p, q, obs, extra, eligible = rec
                calls = []

                def check(j):
                    assert j == max(ch, extra) and z["tapes"][r, t, 1 + j] == ans
                    calls.append("check")
                    return int(ans)

                def audit(j):
                    assert obs >= 0 and obs == z["tapes"][r, t, 3 + j]
                    calls.append("audit")
                    return int(obs)

                oracle = (
                    (z["rates"][r, t], int(z["states"][r, t, 1]))
                    if b.name == "oracle"
                    else None
                )
                event, log = b.choose(
                    desc,
                    int(z["ctx"][t]),
                    z["gap"][t],
                    check,
                    audit,
                    int(z["tie"][t]),
                    oracle,
                )
                assert event == tuple(rec)
                assert calls == ["audit"] * int(obs >= 0) + ["check"] * int(
                    ch >= 0 or (extra >= 0 and b.name != "copy")
                )
                if extra >= 0:
                    assert eligible and not p and not q and ch < 0 and obs < 0
                if k == 0:
                    assert log == tuple(z["traces"][r, t])
                if k == 1:
                    assert extra < 0
                b.observe(z["cache"][t, :2])
    np.testing.assert_array_equal(a.maps, z["endmaps"])
    np.testing.assert_array_equal(a.born, z["endborn"])
    p = per(z)
    row = dict(
        seed=seed,
        c=c,
        d=d,
        e=e,
        bad=int(z["bad"]),
        role=int(z["role"]),
        maps=len(a.maps),
        examples=int(z["examples"]),
        **{k: v[0] for k, v in p.items() if v.shape == (len(METHODS),)},
    )
    arms = [
        dict(
            seed=seed,
            method=m,
            primary=p["primary"][k],
            **{
                name + "_" + key: v[r, k]
                for r, name in enumerate(PATHS)
                for key, v in p.items()
                if v.shape == (len(PATHS), len(METHODS))
            },
        )
        for k, m in enumerate(METHODS)
    ]
    return p, row, arms


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        out = list(pool.map(replay, JOBS))
    assert report([r[0] for r in out]) == Path("summary.json").read_text()
    table("lives.csv", [r[1] for r in out])
    for n in range(3):
        table(f"arms{n+1}.csv", [a for r in out[10 * n : 10 * n + 10] for a in r[2]])
    print(
        "verified",
        len(out),
        "lives",
        len(out) * N * len(PATHS) * len(METHODS),
        "decisions",
        sum(r[1]["examples"] for r in out),
        "training purchases",
    )
