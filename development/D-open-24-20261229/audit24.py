"""Audit the recorded actions from observed feedback; exploratory blockade of allocation."""

import csv
import io
import json
from pathlib import Path
import numpy as np
from unittest.mock import patch
from memory24 import Memory
from agent24 import Agent, known
from trial24 import JOBS, PATHS, METHODS, Task, damage, state
from measure24 import per, report


def replay(z, seed):
    a = Agent(seed)
    c = z["cuts"]
    for t, (_, _, query, base, u, v) in enumerate(z["obs"]):
        if t == c[4]:
            before = a.fork(lock=False)
            check(z, a, "prior")
        if t == c[5]:
            back = a.fork(lock=False)
            check(z, a, "x0")
        decision = a.choose(int(query), u, v)
        assert tuple(z["rows"][0, t, 0]) == decision[:4]
        assert z["rowsscore"][0, t, 0] == np.float32(decision[4])
        ids = z["layouts"][z["worlds"][0, t], list(decision[:2])]
        loss = z["ledger"][t, ids, 0]
        assert np.isfinite(loss).all()
        a.observe(loss, base)
    check(z, a, "end0_0")
    return before, back


def check(z, a, tag):
    values = {}
    state(values, tag, a)
    for k, v in values.items():
        np.testing.assert_array_equal(v, z[k])


def intervene(z, seed, a, times):
    # Offline experiment only. No allocations, normal writes, selection and learning.
    trace = []
    words = z["words"].tolist()
    layout = z["layouts"][2]
    with patch("agent24.CAP", 0):
        for t in times:
            pos, key, q, base, u, v = z["obs"][t]
            decision = a.choose(int(q), u, v)
            rec = layout[list(decision[:2])]
            ledger = z["ledger"][t, rec].copy()
            if np.isnan(ledger).any():
                task = Task(seed, int(pos), words)
                assert task.query == q and task.key == key
                ledger = np.array([task.read(k) for k in rec])
            a.observe(ledger[:, 0], base)
            trace.append([*decision, *ledger[:, 0], float(rec[0] == key), ledger[0, 1]])
    return np.array(trace)


def inspect(seed, z, extra):
    c = z["cuts"]
    assert np.isfinite(z["obs"]).all()
    assert (z["obs"][c[3] : c[4], 1] != z["h"]).all()
    for r in (1, 2, 3):
        np.testing.assert_array_equal(z["rows"][0, : c[4]], z["rows"][r, : c[4]])
    for k in ("rows", "fault", "frozen"):
        assert (z[k][..., 0] != z[k][..., 1]).all()
    assert np.array_equal(z["rows"][:, :, 1], z["rows"][:, :, 5])
    before, back = replay(z, seed)
    if seed == JOBS[0]:
        m = Memory(z["words"].tolist(), back)
        session = json.dumps(m.state(), indent=2, allow_nan=False) + "\n"
        write("session.json", session)
        clone = Memory.load(json.loads(session))
        assert clone.state() == m.state()
        _, _, q, _, u, v = z["obs"][c[5]]
        assert clone.agent.choose(int(q), u, v)[:4] == tuple(z["rows"][0, c[5], 0])
    j = before.active
    (fault, _), k = damage(before, z["layouts"][2], int(z["h"]))
    assert k == z["damage"]
    first = np.arange(c[5], c[5] + 24)
    period = np.arange(c[4], c[5])
    new = intervene(z, seed, back, first)
    local = intervene(z, seed, fault, period)
    extra[f"back{seed}"] = new
    extra[f"fault{seed}"] = local
    for name, obj in (("r", back), ("f", fault)):
        for attr, item in (
            ("maps", obj.maps),
            ("w", obj.gate.w),
            ("p", obj.gate.p),
            ("count", obj.count),
        ):
            extra[f"{name}{attr}{seed}"] = np.array(item)

    def correct(m):
        return known(m) & (z["layouts"][2, m.argmax(1)] == np.arange(6))

    original = correct(before.maps[j]) & (np.arange(6) != z["h"])
    ok = correct(fault.maps[j])
    v = per(z)
    row = dict(
        seed=seed, n=int(c[-1]), nX=len(period), prior=j, h=int(z["h"]), damaged=int(k)
    )
    for label in (
        "partial",
        "fill",
        "keep",
        "grow",
        "override",
        "prior_links",
        "prior_known",
        "reuse",
        "Bsplit",
        "Tsplit",
        "Dsplit",
        "stable",
    ):
        row[label] = int(v[label])
    y = z["rows"][0, first, 0]
    key = z["obs"][first, 1]
    hit = z["layouts"][2, y[:, 0]] == key
    r = z["fault"][:, 0]
    row.update(
        repaired=int(v["repair"][0]),
        unrepaired_control=int(v["repair"][1]),
        repair_block_growth=int(k >= 0 and ok[original].all()),
        fault_grew=int((r[:, 3] >= 2).any()),
        fault_mse=v["fault_perf"][0, 1],
        fault_mse_block=local[:, 8].mean(),
        return_grew=int((y[:, 3] >= 2).any()),
        return_used=int((y[:, 2] == j).any()),
        return_hits=int(hit.sum()),
        return_old_hits=int(((y[:, 2] == j) & hit).sum()),
        return_hits_block=int(new[:, 7].sum()),
        return_old_hits_block=int(((new[:, 2] == j) * new[:, 7]).sum()),
        return_mse=v["Cback"][0, 1],
        return_mse_block=new[:, 8].mean(),
        frozen_hits=round(24 * v["frozen"][0, 0]),
        removed_hits=round(24 * v["frozen"][1, 0]),
        early_T=int((z["rows"][3, period[:6], 0, 3] == 3).any()),
    )
    costs = []
    for i, name in enumerate(PATHS):
        for m, method in enumerate(METHODS):
            sizes = len(z[f"end{i}_{m}maps"])
            events = z["rows"][i, :, m, 3]
            costs.append(
                [
                    seed,
                    name,
                    method,
                    2 * c[-1],
                    sizes,
                    36 * sizes,
                    int((events == 3).sum()) if m < 6 else "",
                    *v[name + "X"][m],
                    *v[name + "back"][m],
                ]
            )
    return row, costs


def write(path, s):
    if Path(path).exists():
        assert Path(path).read_text() == s
    else:
        Path(path).write_text(s)


def table(path, rows):
    stream = io.StringIO()
    csv.writer(stream, lineterminator="\n").writerows(rows)
    write(path, stream.getvalue())


if __name__ == "__main__":
    assert report() == Path("summary.json").read_text()
    rows = []
    costs = []
    for start in range(0, 30, 5):
        ex = {}
        for seed in JOBS[start : start + 5]:
            with np.load(f"raw/life{seed}.npz") as f:
                row, charge = inspect(seed, dict(f), ex)
            rows.append(row)
            costs.extend(charge)
        path = Path(f"additional{start//5}.npz")
        if path.exists():
            with np.load(path) as old:
                assert set(ex) == set(old.files)
                for k, v in ex.items():
                    np.testing.assert_array_equal(v, old[k], strict=True)
        else:
            np.savez_compressed(path, **ex)
    table("lives.csv", [list(rows[0])] + [list(v.values()) for v in rows])
    table(
        "arms.csv",
        [
            [
                "seed",
                "world",
                "policy",
                "reads",
                "modules",
                "weights",
                "partial_splits",
                "accuracy_X",
                "MSE_X",
                "accuracy_return24",
                "MSE_return24",
            ]
        ]
        + costs,
    )
    print(
        "summaries, matching prefixes, read limits, keys, choices, weights and continuations verified"
    )
    for k in rows[0]:
        print(k, sum(r[k] for r in rows))
