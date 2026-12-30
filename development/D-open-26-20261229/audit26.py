"""Reconstruct choices, exposure and complete trajectories without reading future errors."""

from pathlib import Path
import csv
import io
import json
import numpy as np
from agent26 import METHODS, PATHS, JOBS, Player, load, damage, values
from trial26 import CASES
from measure26 import per, report, counterfactual
from memory26 import Memory


def write(file, s):
    if Path(file).exists():
        assert Path(file).read_text() == s
    else:
        Path(file).write_text(s)


def table(file, rows):
    s = io.StringIO()
    w = csv.DictWriter(s, list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    write(file, s.getvalue())


def models(z):
    return [
        load(z, k) for k in ("round1_0_", "round1_1_", "round1_2_", "v16", "initial")
    ]


def replay(z, seed, r, policy, stop=None):
    if policy == 5:
        a = Player(seed, "wait")
    else:
        a = Player(seed, "long", models(z)[policy])
    c = z["cuts"]
    for t, (_, _, q, b, u, v) in enumerate(z["obs"]):
        if r == 4 and t == c[4]:
            (a, _), row = damage(a, z["layouts"][2], int(z["h"]))
            assert row == z[f"fault{policy}"]
        if t == stop:
            return a
        decision = a.choose(int(q), u, v)
        assert tuple(z["rows"][r, t, policy]) == decision
        ids = z["layouts"][z["worlds"][r, t], list(decision[:2])]
        loss = z["ledger"][t, ids, 0]
        assert np.isfinite(loss).all()
        a.observe(loss, b)
    np.testing.assert_array_equal(a.maps, z[f"end{r}_{policy}maps"])
    np.testing.assert_array_equal(a.born, z[f"end{r}_{policy}born"])
    return a


def check(seed, z):
    c = z["cuts"]
    span = int(z["L"])
    assert 2 <= span <= 16
    assert set(z["words"]) != set(z["train_words"])
    assert (z["obs"][c[3] : c[4], 1] != z["h"]).all()
    for name in ("rows", "uniform", "paired", "alt"):
        a = z[name]
        assert ((a[..., 0] != a[..., 1]) | (a[..., 0] == -2)).all()
    for r in range(1, 5):
        np.testing.assert_array_equal(z["rows"][0, : c[4]], z["rows"][r, : c[4]])
    np.testing.assert_array_equal(
        z["rows"][0, : c[4] + span + 1], z["rows"][1, : c[4] + span + 1]
    )
    for i, j in np.argwhere(z["starts"] >= 0):
        pair = z["paired"][i, j]
        assert pair[0, 0, 0, 3] != pair[0, 1, 0, 3]
        np.testing.assert_array_equal(pair[0, :, 0], pair[1, :, 0])
        assert (z["labels"][i, j] >= 0).all() and (z["labels"][i, j] <= 1).all()
    for r in range(6):
        replay(z, seed, r, 0)
        replay(z, seed, r, 5)
    for case, t in enumerate(z["times"]):
        if t < 0:
            continue
        r = case % 5
        a = replay(z, seed, r, 5, t)
        ctx = a.info(int(z["obs"][t, 2]))
        assert set(ctx[1]) == set(np.flatnonzero(z["alt"][case, :, 0, 0] >= 0))
        for k, m in enumerate(models(z)):
            scores = values(m, ctx[0])
            np.testing.assert_array_equal(scores, z["estimates"][case, k])
            assert min(ctx[1], key=lambda op: scores[op]) == z["choice"][case, k]
        assert z["choice"][case, 5] == z["rows"][r, t, 5, 3]
        for op in ctx[1]:
            b = a.fork(lock=False)
            b.method = "long"
            b.weights = load(z, "round1_0_")
            b.force = op
            for offset, move in enumerate(z["alt"][case, op]):
                s = int(t + offset)
                _, _, q, base, u, v = z["obs"][s]
                assert b.choose(int(q), u, v) == tuple(move)
                ids = z["layouts"][z["worlds"][r, s], move[:2]]
                loss = z["ledger"][s, ids, 0]
                assert np.isfinite(loss).all()
                b.observe(loss, base)
    if seed == JOBS[0]:
        a = replay(z, seed, 0, 0, c[5])
        m = Memory(z["words"].tolist(), a)
        session = json.dumps(m.state(), allow_nan=False, indent=2) + "\n"
        write("session.json", session)
        clone = Memory.load(json.loads(session))
        assert clone.state() == m.state()
        for t in range(c[5], c[-1]):
            _, _, q, b, u, v = z["obs"][t]
            action = clone.agent.choose(int(q), u, v)
            assert action == tuple(z["rows"][0, t, 0])
            rec = z["layouts"][2, list(action[:2])]
            clone.agent.observe(z["ledger"][t, rec, 0], b)
        np.testing.assert_array_equal(clone.agent.maps, z["end0_0maps"])


def main():
    assert report() == Path("summary.json").read_text()
    rows = []
    arms = []
    tests = []
    for seed in JOBS:
        with np.load(f"raw/life{seed}.npz") as f:
            z = dict(f)
        check(seed, z)
        p = per(z)
        c = z["cuts"]
        loss = counterfactual(z)
        for i, path in enumerate(CASES):
            for op in np.flatnonzero(np.isfinite(loss[i])):
                row = dict(
                    seed=seed,
                    case=path,
                    step=int(z["times"][i]),
                    action=op,
                    mse=loss[i, op],
                )
                for k, method in enumerate(METHODS):
                    row[method] = int(z["choice"][i, k])
                    if k < 5:
                        row[method + "_pred"] = z["estimates"][i, k, op]
                tests.append(row)
        row = dict(
            seed=seed,
            n=int(c[-1]),
            x=int(c[5] - c[4]),
            L=int(z["L"]),
            pairs=int(z["n0"] + z["n1"]),
            points=p["npoints"],
            comparisons=p["npairs"],
        )
        for k in (
            "primary",
            "whole",
            "reuse",
            "repair",
            "eligible",
            "create",
            "latency",
            "early",
            "stable",
            "B_allocated",
            "C_allocated",
            "order",
            "local",
        ):
            row[k] = p[k][0]
        row.update(
            changed=p["changes"][0], helped=p["changes"][1], hurt=p["changes"][2]
        )
        rows.append(row)
        for j, name in enumerate(METHODS):
            rec = dict(
                seed=seed,
                policy=name,
                reads=12 * int(c[-1]),
                primary=p["primary"][j],
                whole=p["whole"][j],
                large=int(p["bad"][j]),
                early=int(p["early"][j]),
                create=int(p["create"][j]),
                repair=int(p["repair"][j]),
                reuse=int(p["reuse"][j]),
                local=p["local"][j],
                order=p["order"][j] if j < 5 else "",
            )
            for i, path in enumerate(PATHS):
                rec[path + "_modules"] = int(p[path + "_size"][j])
                rec[path + "_mse"] = p[path + "_X"][j, 1]
                rec[path + "_hits"] = p[path + "_X"][j, 0]
            rec["R_mse"] = p["C_back"][j, 1]
            for k, op in enumerate(
                ("keep", "recall", "repair_action", "probe", "grow")
            ):
                rec[op] = int(p["actions"][j, k])
            arms.append(rec)
    table("lives.csv", rows)
    table("arms.csv", arms)
    table("forks.csv", tests)
    print(
        "summary, observed feedback, common-state checks, weights and continuation verified"
    )
    print("alternatives", len(tests))
    print("totals", [(k, sum(r[k] for r in rows)) for k in rows[0]])
    print(
        "failures",
        [
            (
                r["seed"],
                round(r["primary"], 4),
                r["probe"],
                r["keep"],
                r["grow"],
                r["C_modules"],
            )
            for r in arms
            if r["policy"] == "self" and r["large"]
        ],
    )


if __name__ == "__main__":
    main()
