"""Replay paid observations, reconstruct paired costs and export diagnostics."""

from itertools import groupby
import json
from pathlib import Path
import numpy as np
from agent27 import (
    JOBS,
    METHODS,
    PATHS,
    FAM,
    FAMILIES,
    OPS,
    CAP,
    THRESHOLD,
    damage,
    world,
    models,
    load,
    agents,
)
from trials27 import challenge
from measure27 import report, per
from memory27 import Memory
from audit26 import table, write


def pairs(z, seed, key):
    words, _, layouts, *_ = world(seed)
    assert words == z[key + "words"].tolist()
    steps = z[key + "steps"]
    bank = z[key + "bank"]
    pre = z[key + "pre"]
    logs = z[key + "logs"]
    for i, cut in enumerate(steps):
        pattern, indices, _ = challenge(seed, i)
        for f, t in enumerate(cut):
            end = t if t >= 0 else 96
            assert np.all(
                pre[
                    i,
                    f,
                    :end,
                    :,
                ]
                >= -1
            )
            assert np.all(pre[i, f, end:] == -2)
            if t < 0:
                assert (
                    np.all(logs[i, f] == -2)
                    and np.isnan(z[key + "results"][i, f]).all()
                )
                continue
            ops = pre[i, f, :t, 3]
            assert (ops == OPS[f]).sum() >= 2
            assert f in [FAM[k] for k in ops if k >= 0][-3:]
            assert logs[i, f, 0, 0, 3] == OPS[f] and FAM[logs[i, f, 1, 0, 3]] != f
            for j, branch in enumerate(logs[i, f]):
                idx = slice(t, t + 24)
                progs = layouts[pattern[idx, None], branch[:, :2]]
                paid = bank[indices[idx, None], progs]
                assert np.isfinite(paid).all()
                costs = paid[:, 0].copy()
                costs[:, 0] = np.minimum(0.5, costs[:, 0])
                np.testing.assert_array_equal(
                    costs.mean(0), z[key + "results"][i, f, j]
                )
    return int(len(z[key + "prefix"]) + np.where(steps < 0, 96, steps + 48).sum())


def replay(z, seed):
    c = z["cuts"]
    base, old = models(seed)
    nets = [load(z, f"net{k}_") for k in range(3)]
    reviews = []
    for r in range(6):
        group = agents(seed, base, old, nets)
        for t, (_, _, q, b, u, v) in enumerate(z["obs"]):
            for k, a in enumerate(group):
                if r == 4 and t == c[4]:
                    (a, _), row = damage(a, z["layouts"][2], int(z["h"]))
                    assert row == z[f"fault{k}"]
                    group[k] = a
                if seed == JOBS[0] and r == 0 and k == 0 and t == c[5]:
                    data = Memory(z["testwords"].tolist(), a).state()
                    write("session.json", json.dumps(data, allow_nan=False) + "\n")
                    a = group[k] = Memory.saved().agent
                move = a.choose(int(q), u, v)
                assert move == tuple(z["rows"][r, t, k])
                if getattr(a, "review", None) is not None:
                    reviews.append((r, t, k, *a.review))
                ids = z["layouts"][z["worlds"][r, t], list(move[:2])]
                loss = z["ledger"][t, ids, 0]
                assert np.isfinite(loss).all()
                a.observe(loss.tolist(), float(b))
        for k, a in enumerate(group):
            assert len(a.maps) <= CAP
            np.testing.assert_array_equal(a.maps, z[f"end{r}_{k}maps"])
            np.testing.assert_array_equal(a.born, z[f"end{r}_{k}born"])
    reviews.sort(key=lambda row: (row[1], row[0], row[2]))
    np.testing.assert_array_equal(np.array(reviews).reshape(-1, 6), z["reviews"])


def audit(seed, z, lives, arms, loops):
    c = z["cuts"]
    for k in (
        "rows",
        "trainpre",
        "testpre",
        "trainlogs",
        "testlogs",
        "trainprefix",
        "testprefix",
    ):
        x = z[k]
        assert ((x[..., 0] != x[..., 1]) | (x[..., 0] == -2)).all()
    assert set(z["trainwords"]) != set(z["testwords"])
    assert (z["obs"][c[3] : c[4], 1] != z["h"]).all()
    for r in range(1, 5):
        np.testing.assert_array_equal(z["rows"][0, : c[4]], z["rows"][r, : c[4]])
    stop = c[4] + int(z["L"]) + 1
    np.testing.assert_array_equal(z["rows"][0, :stop], z["rows"][1, :stop])
    train = pairs(z, seed + 700000, "train")
    test = pairs(z, seed, "test")
    replay(z, seed)
    d = per(z)
    lives.append(
        dict(
            seed=seed,
            train_queries=train,
            test_queries=test,
            auto_per_policy=6 * c[-1],
            train_pairs=(z["trainsteps"] >= 0).sum(),
            test_pairs=d["coverage"].sum(),
            overlap=len(set(z["trainwords"]) & set(z["testwords"])),
            **dict(
                zip(("progress", "counts", "shuffle", "repeat", "change"), d["local"])
            ),
        )
    )
    for k, name in enumerate(METHODS):
        sizes = [d[p + "_size"][k] for p in PATHS]
        arms.append(
            dict(
                seed=seed,
                policy=name,
                **{
                    v: d[v][k]
                    for v in (
                        "primary",
                        "whole",
                        "bad",
                        "eligible",
                        "repair",
                        "reuse",
                        "create",
                        "stable",
                        "early",
                    )
                },
                **{p: d[p + "_X"][k, 1] for p in PATHS},
                back=d["C_back"][k, 1],
                max_maps=max(sizes),
                cap_paths=sizes.count(CAP),
                total_maps=sum(sizes),
            )
        )
        runs = [[] for _ in FAMILIES]
        for path in z["rows"]:
            explicit = [FAM[a] for a in path[:, k, 3] if a >= 0]
            for f, g in groupby(explicit):
                size = len(list(g))
                if size >= 2:
                    runs[f].append(size)
        reviews = z["reviews"][z["reviews"][:, 2] == k]
        for f, group in enumerate(FAMILIES):
            preds = [x for _, _, _, op, _, x in reviews if FAM[int(op)] == f]
            loops.append(
                dict(
                    seed=seed,
                    policy=name,
                    family=group,
                    runs=len(runs[f]),
                    events=sum(runs[f]),
                    longest=max(runs[f], default=0),
                    reviews=len(preds),
                    changed=sum(x >= THRESHOLD for x in preds),
                )
            )


if __name__ == "__main__":
    assert Path("summary.json").read_text() == report()
    lives, arms, loops = [], [], []
    for seed in JOBS:
        with np.load(f"raw/life{seed}.npz", allow_pickle=False) as z:
            audit(seed, dict(z), lives, arms, loops)
    table("lives.csv", lives)
    table("arms.csv", arms)
    table("loops.csv", loops)
    print(
        "verified",
        len(lives),
        "lives",
        len(arms) * 6,
        "paths",
        sum(row["auto_per_policy"] for row in lives) * len(METHODS),
        "decisions",
    )
