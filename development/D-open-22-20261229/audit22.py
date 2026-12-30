"""Reconstruct choices from observation logs, check archive lineage and summarize failures."""

import argparse
import csv
import io
import json
from pathlib import Path
import sys
import numpy as np
from agent22 import Agent, METHODS, PREV
from trial22 import FORKS, PATHS, SEEDS, LIMIT, schedule
from measure22 import per_life, report

sys.path.append(str(PREV.parents[1] / "tools"))
from verify import verify  # noqa: E402


def trace(seed, z):
    x = z["rows"]
    c = z["cuts"]
    obs = z["observed"]
    for a, b in zip(schedule(seed), (c, z["layouts"])):
        np.testing.assert_array_equal(a, b)
    assert np.isfinite(x).all()
    assert np.all(x[:, :, :, 0] != x[:, :, :, 1])
    for i in range(1, 4):
        # The first decision at the hidden change cannot use the new outcome.
        t = c[1 if i == 3 else 2]
        np.testing.assert_array_equal(x[i, :t], x[0, :t])
        np.testing.assert_array_equal(x[i, t, :, :5], x[0, t, :, :5])
    for i, path in enumerate(PATHS):
        for j, name in enumerate(METHODS):
            birth = z[f"birth{i}_{j}"]
            assert np.all(birth[x[i, :, j, 2].astype(int)] <= np.arange(c[-1]))
        for stage, letter in enumerate(path):
            sl = slice(*c[stage : stage + 2])
            ans = z["layouts"]["ABC".index(letter)][x[i, sl, :, 0].astype(int)]
            np.testing.assert_array_equal(ans == obs[sl, :1], x[i, sl, :, 7])
    for r, (path, stage) in enumerate(FORKS):
        i = PATHS.index(path)
        # Compare every original/saved weight, excluding the plastic working copy.
        prior = z[f"prior{r}"]
        np.testing.assert_array_equal(prior[1:], z[f"maps{i}_0"][1 : len(prior)])
        frozen = z["diagnostic"][r]
        assert np.all(frozen[:, 1, 2] == x[i, c[stage] - 1, 0, 2])
        births = z[f"birth{i}_0"][frozen[:, 2, 2].astype(int)]
        assert not np.any((births > c[1]) & (births <= c[2]))
        for j in range(3):
            selected = frozen[:, j, 2].astype(int)
            q = obs[c[stage] : c[stage] + LIMIT, 1].astype(int)
            addr = prior[selected, q].argmax(1)
            np.testing.assert_array_equal(addr, frozen[:, j, 0])
    # Replay learning of the ABAB controller with no key, clean error or permutation input.
    a = Agent(seed)
    snap = None
    for t, (event, row) in enumerate(zip(obs, x[0, :, 0])):
        if t == c[2]:
            snap = json.dumps(a.state(), allow_nan=False, indent=2) + "\n"
            a = Agent.load(json.loads(snap))
        decision = a.choose(int(event[1]), *event[3:])
        if not np.array_equal(decision, row[:5]):
            raise AssertionError((seed, t))
        a.observe(row[5:7], event[2])
    np.testing.assert_array_equal(a.maps, z["maps0_0"])
    np.testing.assert_array_equal(a.born, z["birth0_0"])
    np.testing.assert_array_equal(a.judge.w, z["w0_0"])
    np.testing.assert_array_equal(a.judge.p, z["p0_0"])
    return snap


def detail(s, i, z):
    c = z["cuts"]
    obs = z["observed"]
    m = per_life(z)
    a = z["rows"][0, :, 0]
    b = z["birth0_0"]
    ids = np.flatnonzero((b > c[1]) & (b <= c[2]))
    pos = z["maps0_0"][ids].argmax(2)
    got = z["layouts"][1][pos]
    first = slice(c[3], c[3] + LIMIT)
    q = obs[first, 1].astype(int)
    target = obs[first, 0].astype(int)
    best = int(np.max(np.sum(got[:, q] == target, axis=1), initial=0))
    used = np.isin(a[first, 2], ids)
    old = z["rows"][1, c[2] : c[3], 0]
    pre = z["birth1_0"][old[:, 2].astype(int)]
    prev_used = (pre <= c[2]) & (old[:, 2] > 0)
    return dict(
        seed=s + 100 + i,
        tasks=int(c[-1]),
        first_B=int(c[1]),
        return_A=int(c[2]),
        return_B=int(c[3]),
        archive=int(m["ABAB_archive"]),
        saved_B=len(ids),
        best_B_links=int((got == np.arange(6)).sum(1).max(initial=0)),
        best_B_hits=best,
        calls_B=int(used.sum()),
        hits_B=int(m["ABAB_3_reuse"]),
        hits_A=int(m["ABAB_2_reuse"]),
        alarm_A=int(m["ABAB_alarm"]),
        alarm_stable=int(m["ABBB_alarm"]),
        alarm_C=int(m["ABCB_alarm"]),
        false_A=int(m["AAAA_alerts"]),
        prior_B_hits=int(a[c[2] - 24 : c[2], 7].sum()),
        active_B=int(a[c[2] - 1, 2]),
        return_A_accuracy=float(a[c[2] : c[2] + 24, 7].mean()),
        return_B_accuracy=float(a[first, 7].mean()),
        frozen_B_hits=int(z["diagnostic"][1, :, 0, 7].sum()),
        ablated_B_hits=int(z["diagnostic"][1, :, 2, 7].sum()),
        C_old_calls=int(prev_used.sum()),
        C_tasks=len(old),
        C_old_hits=int(old[prev_used, 7].sum()),
        C_mse=float(old[:, 8].mean()),
        C_continuous=float(m["ABCB_2"][1, 1]),
        C_delay=int(m["ABCB_2_delay"][0, 0]),
    )


def diagnostics():
    rows = []
    for s in SEEDS:
        for i in range(10):
            seed = s + 100 + i
            with np.load(f"raw/life{seed}.npz") as f:
                z = dict(f)
            snap = trace(seed, z)
            if s == SEEDS[0] and i == 0:
                session = snap
            rows.append(detail(s, i, z))
    table = io.StringIO()
    wr = csv.DictWriter(table, fieldnames=list(rows[0]), lineterminator="\n")
    wr.writeheader()
    wr.writerows(rows)
    print("lives", len(rows), "tasks", sum(r["tasks"] for r in rows))
    return {"lives.csv": table.getvalue(), "session.json": session}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--save", action="store_true")
    args = p.parse_args()
    for folder in [PREV] if args.save else [PREV, Path(__file__).resolve().parent]:
        print(folder.name, verify(folder / "SHA256SUMS"), flush=True)
    assert report() == Path("summary.json").read_text()
    for path, text in diagnostics().items():
        if args.save:
            with Path(path).open("x") as f:
                f.write(text)
        else:
            assert Path(path).read_text() == text
