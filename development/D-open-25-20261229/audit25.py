"""Reconstruct choices using observed feedback only. Export primary life-level tables."""

from pathlib import Path
import csv
import json
import io
import numpy as np
from memory25 import Memory
from agent25 import Agent
from trial25 import JOBS, METHODS, PATHS, damage
from measure25 import per, report


def write(file, s):
    if Path(file).exists():
        assert Path(file).read_text() == s
    else:
        Path(file).write_text(s)


def table(file, rows):
    s = io.StringIO()
    writer = csv.DictWriter(s, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    write(file, s.getvalue())


def replay(seed, z, r, stop=None):
    a = Agent(seed, "long", [z[f"weights0_{i}"] for i in range(4)])
    c = z["cuts"]
    for t, (_, _, q, b, u, v) in enumerate(z["obs"]):
        if r == 4 and t == c[4]:
            (a, _), row = damage(a, z["layouts"][2], int(z["h"]))
            assert row == z["fault0"]
        if t == stop:
            return a
        decision = a.choose(int(q), u, v)
        assert tuple(z["rows"][r, t, 0]) == decision
        ids = z["layouts"][z["worlds"][r, t], list(decision[:2])]
        loss = z["ledger"][t, ids, 0]
        assert np.isfinite(loss).all()
        a.observe(loss, b)
    np.testing.assert_array_equal(a.maps, z[f"end{r}_0maps"])
    np.testing.assert_array_equal(a.born, z[f"end{r}_0born"])
    return a


def check(seed, z):
    c = z["cuts"]
    span = int(z["L"])
    assert 2 <= span <= 16
    assert set(z["words"]) != set(z["train_words"])
    assert (z["obs"][c[3] : c[4], 1] != z["h"]).all()
    for name in ("rows", "training", "delayC", "delayT", "blockR", "blockF"):
        assert (z[name][..., 0] != z[name][..., 1]).all()
    for r in range(1, 5):
        np.testing.assert_array_equal(z["rows"][0, : c[4]], z["rows"][r, : c[4]])
    np.testing.assert_array_equal(
        z["rows"][0, : c[4] + span + 1], z["rows"][1, : c[4] + span + 1]
    )
    for key in ("delayC", "delayT", "blockR", "blockF"):
        assert (z[key][: 16 if key.startswith("delay") else None, 3] != 4).all()
    for r in range(6):
        replay(seed, z, r)
    if seed == JOBS[0]:
        a = replay(seed, z, 0, c[5])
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
    for seed in JOBS:
        with np.load(f"raw/life{seed}.npz") as f:
            z = dict(f)
        check(seed, z)
        p = per(z)
        c = z["cuts"]
        row = dict(
            seed=seed,
            n=int(c[-1]),
            x=int(c[5] - c[4]),
            L=int(z["L"]),
            samples=int(z["samples"].sum()),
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
        ):
            row[k] = p[k][0]
        for k in ("delayC", "delayT", "blockR", "blockF"):
            row[k] = p[k][1]
        rows.append(row)
        for i, path in enumerate(PATHS):
            for j, name in enumerate(METHODS):
                events = z["rows"][i, :, j, 3]
                size = int(p[path + "_size"][j])
                item = dict(
                    seed=seed,
                    world=path,
                    policy=name,
                    reads=2 * int(c[-1]),
                    modules=size,
                    routing_weights=36 * size,
                    acc_X=p[path + "_X"][j, 0],
                    mse_X=p[path + "_X"][j, 1],
                    acc_back=p[path + "_back"][j, 0],
                    mse_back=p[path + "_back"][j, 1],
                    mse_life=p[path + "_life"][j, 1],
                    primary=p["primary"][j],
                    early=int(p["early"][j]),
                    create=int(p["create"][j]),
                    repair=int(p["repair"][j]),
                    reuse=int(p["reuse"][j]),
                )
                for k, op in enumerate(
                    ("keep", "recall", "repair_action", "probe", "grow")
                ):
                    item[op] = int((events == k).sum()) if name != "v15" else ""
                arms.append(item)
    table("lives.csv", rows)
    table("arms.csv", arms)
    print(
        "All recorded holdout decisions of long agent replayed, weights and summary match"
    )
    for k in rows[0]:
        print(k, sum(r[k] for r in rows))
    print(
        "cap C",
        sum(
            a["modules"] == 8 and a["world"] == "C" and a["policy"] == "long"
            for a in arms
        ),
    )
    print(
        "actions",
        [
            sum(a[k] for a in arms if a["policy"] == "long")
            for k in ("keep", "recall", "repair_action", "probe", "grow")
        ],
    )


if __name__ == "__main__":
    main()
