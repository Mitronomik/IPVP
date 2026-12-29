"""Replay all policies, feeding only the observations in each paid transcript."""

from pathlib import Path
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from agent32 import JOBS, PATHS, METHODS, N, Review, backbone, describe, Policy, rng
from learn32 import POP, GEN, WIDTH
from memory32 import Memory
from trials32 import args_for, control
from measure32 import report, per
from audit26 import write, table


def replay(seed):
    with np.load(f"raw/life{seed}.npz", allow_pickle=False) as f:
        z = dict(f)
    stream = rng(seed, 322)
    for i in range(GEN):
        pop = z["mean"][i] + z["sd"][i] * stream.normal(size=(POP, WIDTH))
        assert len(set(z["elite"][i])) == 10
        assert z["scores"][i, z["elite"][i, 0], 0] == z["scores"][i, :, 0].max()
    np.testing.assert_array_equal(pop[z["elite"][-1, 0]], z["actor"])
    c, d, e = z["cuts"]
    for k in ("events", "traces"):
        for r in range(1, 7):
            np.testing.assert_array_equal(z[k][r, :c], z[k][0, :c])
        np.testing.assert_array_equal(z[k][1, :d], z[k][3, :d])
        np.testing.assert_array_equal(z[k][3, :e], z[k][4, :e])
    a = backbone(seed - 200000)[0]
    a.seed = seed
    args = args_for(seed, z)
    groups = [[Review(m, *args) for m in METHODS] for r in PATHS]
    times = (0, c, d, e, N)
    original = [Policy("repair", *args[:4]) for r in PATHS]
    for t in range(N + 1):
        if t in times:
            for r, group in enumerate(groups):
                np.testing.assert_array_equal(
                    np.array([b.state() for b in group]), z["states"][r, times.index(t)]
                )
        if t == N:
            break
        if seed == JOBS[0] and t == 160:
            m = Memory.fresh(seed, z["words"].tolist())
            m.router.agent = a
            m.policy = groups[4][0]
            write("session.json", json.dumps(m.state(), allow_nan=False) + "\n")
            m = Memory.saved()
            a = m.router.agent
            groups[4][0] = m.policy
        key, err, u, v, i, j = z["records"][t, :6]
        assert a.choose(int(key), u, v) == tuple(z["moves"][t])
        a.observe([float(i), float(j)], float(err))
        desc = describe(z["rows"][t])
        price = int(z["price"][t])
        gap = z["gap"][t]
        loss = z["cache"][t, :2]
        for r, group in enumerate(groups):
            fn, bad = control(PATHS[r], t, c, d, e)
            fee = 3 if r == 8 else 1
            assert bool(z["modes"][r, t, 0]) == bad
            for k, b in enumerate(group):
                rec = z["events"][r, t, k]
                calls = []

                def check(ch):
                    assert ch == rec[0]
                    calls.append("buy")
                    return int(rec[1])

                def audit(ch):
                    assert rec[5] >= 0 and ch == z["q"].argmin()
                    calls.append("test")
                    return int(rec[5])

                event, log = b.choose(desc, gap, price, check, audit, fee, fn)
                assert event == tuple(rec)
                assert calls == ["test"] * int(rec[5] >= 0) + ["buy"] * int(rec[0] >= 0)
                if rec[5] >= 0:
                    target, truth, coin = z["cal"][t]
                    mistakes = (coin if bad and k != 6 else truth) != target
                    assert rec[5] == (4 * mistakes[0] if r == 7 else mistakes.sum())
                if rec[0] >= 0:
                    assert rec[1] == (z["coin"][t] if bad else z["service"][t, rec[0]])
                else:
                    assert rec[1] == desc[0]
                if k == 0:
                    assert log == tuple(z["traces"][r, t])
                b.observe(loss)
            if r not in (5, 6):
                rec = z["events"][r, t, 3]
                legacy = original[r]

                def primary(p, q, g, price):
                    return fn(p, q, g, price, 0)[0]

                event, _ = legacy.choose(
                    desc, gap, price, lambda ch: int(rec[1]), primary
                )
                assert event == tuple(rec[:5])
                legacy.observe(loss)
                np.testing.assert_array_equal(legacy.gate, group[3].base.gate)
    np.testing.assert_array_equal(a.maps, z["endmaps"])
    np.testing.assert_array_equal(a.born, z["endborn"])
    p = per(z)
    lives = dict(
        seed=seed,
        c=c,
        d=d,
        e=e,
        maps=len(a.maps),
        **{k: v[0] for k, v in p.items() if v.ndim == 1},
    )
    arms = [
        dict(
            seed=seed,
            method=m,
            primary=p["primary"][k],
            gd=p["gd"][k],
            **{
                name + "_" + key: v[r, k]
                for r, name in enumerate(PATHS)
                for key, v in p.items()
                if v.ndim == 2
            },
        )
        for k, m in enumerate(METHODS)
    ]
    return p, lives, arms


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
        len(out) * GEN * POP,
        "candidate networks",
    )
