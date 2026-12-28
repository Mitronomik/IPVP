"""Exploratory post hoc replay. Do not feed any outcome into the live policy."""

import csv
import io
import numpy as np
from agent17 import make, design, loss
from agent16 import solve
from world17 import Stream, SEEDS, network


def alternate(x, y, bank):
    best = float("inf")
    for s, g in bank:
        h = design(x, g)
        r = y - h @ g.w
        for i, k in enumerate(g.keys):
            sl = slice(4 + 2 * i, 6 + 2 * i)
            goal = r + h[:, sl] @ g.w[sl]
            w = solve(h[:, sl], goal)
            err = loss(h[:, sl] @ w, goal)
            if err < best:
                best = err
                result = (s, g, i, w)
    return result


def detail():
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(
        [
            "seed",
            "t",
            "snapshots",
            "chosen",
            "old_repair",
            "search_all",
            "deployed",
            "old_clean",
            "all_clean",
            "test_count",
        ]
    )
    for seed in SEEDS:
        net = network(seed)
        with np.load(f"raw/mixed{seed}.npz") as f:
            for i in range(12):
                w = Stream(seed + 100 + i, "mixed")
                agent = make("online", net, w.seed)
                windows = {int(v[0]): v for v in f[f"{i}_feedback"]}
                for t, (x, y) in enumerate(zip(w.x, w.y), 1):
                    _, (_, _, changed), _ = agent.step(x, y)
                    if not changed or t not in windows or t <= w.cuts[14]:
                        continue
                    j = np.searchsorted(w.cuts, t - 1, side="right") - 1
                    if w.kinds[j] != 3:
                        continue
                    p = agent.pending
                    old = p["graphs"][p["ids"].index(2)]
                    z = np.asarray(agent.buf)
                    s, g, k, c = alternate(z[:, :4], z[:, 4:], agent.bank)
                    u = w.x[t : t + 6]
                    before = old.predict(u)
                    matrix = g.w.copy()
                    matrix[4 + k * 2 : 6 + k * 2] = c
                    after = design(u, g) @ matrix
                    noisy = w.y[t : t + 6]
                    clean = w.target[t : t + 6]
                    row = windows[t]
                    assert np.isclose(loss(before, noisy), row[5])
                    writer.writerow(
                        [
                            w.seed,
                            t,
                            len(agent.bank),
                            int(row[1]),
                            row[5],
                            loss(after, noisy),
                            row[3 + int(row[1])],
                            loss(before, clean),
                            loss(after, clean),
                            sum(len(model.keys) for _, model in agent.bank),
                        ]
                    )
                np.testing.assert_array_equal(agent.judge.vector(), f[f"{i}_end"])
    return out.getvalue()


if __name__ == "__main__":
    from pathlib import Path

    result = detail()
    Path("local.csv").write_text(result)
    a = np.loadtxt(io.StringIO(result), delimiter=",", skiprows=1)
    print(
        len(a),
        a.mean(0),
        np.mean(a[:, 5] < a[:, 4] - 1e-10),
        np.mean(a[:, 5] > a[:, 4] + 1e-10),
    )
