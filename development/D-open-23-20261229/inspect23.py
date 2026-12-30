"""Exploratory analysis and replay from the feedback log, after the registered test."""

import csv
import json
import io
from pathlib import Path
import numpy as np
from measure23 import per_life, report
from trial23 import JOBS, PATHS, library, make, archive
from memory23 import Memory


def replay(z, seed, r, stop=None):
    """Supply only chosen losses to the learner. Key and clean MSE are not read."""
    a = make(seed, "full")
    c = z["cuts"]
    x = z["obs"][:, 1:]
    ids = z["rows"][r, :, 0]
    scores = z["rows_score"][r, :, 0]
    losses = z["ledger"][:, :, 0]
    path = PATHS[r]
    layouts = z["layouts"]
    for t, (query, base, u, v) in enumerate(x[:stop]):
        k = int(np.searchsorted(c, t, side="right") - 1)
        layout = layouts["ABCD".index(path[k])]
        choice = a.choose(int(query), u, v)
        assert tuple(ids[t]) == choice[:4] and np.float32(choice[4]) == scores[t]
        observed = losses[t, layout[list(choice[:2])]]
        assert np.isfinite(observed).all()
        a.observe(observed, base)
    if stop is None:
        final = {}
        archive(final, f"{r}_0", a)
        for key, value in final.items():
            np.testing.assert_array_equal(value, z[key])
    return a


def files():
    data = []
    for seed, old, i in JOBS:
        with np.load(f"raw/life{seed}.npz") as f:
            z = dict(f)
        c = z["cuts"]
        for r in (1, 2, 4):
            np.testing.assert_array_equal(z["rows"][0, : c[2]], z["rows"][r, : c[2]])
        assert np.all(z["rows"][..., 0] != z["rows"][..., 1])
        assert (z["layouts"][1] != z["layouts"][3]).sum() == 2
        if seed == JOBS[0][0]:
            saved = Memory(library(old, i), replay(z, seed, 1, c[3]))
            session = json.dumps(saved.state(), indent=2, allow_nan=False) + "\n"
            loaded = Memory.load(json.loads(session))
            assert loaded.state() == saved.state()
            q, _, u, v = z["obs"][c[3], 1:]
            assert loaded.agent.choose(int(q), u, v)[:4] == tuple(z["rows"][1, c[3], 0])
        b = replay(z, seed, 1, c[2])
        full = replay(z, seed, 1)
        replay(z, seed, 0)
        v = per_life(z)
        row = dict(
            seed=seed,
            tasks=int(c[-1]),
            tasks_C=int(c[3] - c[2]),
            draft_at_C=int(b.draft is not None),
            B_sealed=sum(d > 0 for d in b.sealed),
            B_modules=len(b.maps) - 1,
            C_total=len(full.maps),
            C_sealed=sum(0 < d <= c[3] for d in full.sealed),
            new_on_C=int(v["ABCB2new"]),
            strict_C=int(v["ABCB2created"]),
            new_on_D=int(v["ABDB2new"]),
            strict_D=int(v["ABDB2created"]),
            A_hits=int(v["ABAB2hits"]),
            B_hits=int(v["ABAB3hits"]),
            after_C_hits=int(v["ABCB3hits"]),
            MSE_C=v["ABCB2"][0, 1],
            MSE_ban=v["blocked"][1],
            MSE_continuous=v["ABCB2"][-1, 1],
            same_as_ban=int(np.array_equal(z["rows"][1, c[2] : c[3], 0], z["blocked"])),
            probe_full=int(round(v["frozen"][0, 2] * 24)),
            probe_uniform=int(round(v["frozen"][1, 2] * 24)),
            full_hits=int(round(v["frozen"][0, 0] * 24)),
            uniform_hits=int(round(v["frozen"][1, 0] * 24)),
            removed_hits=int(round(v["frozen"][2, 0] * 24)),
        )
        if b.draft is not None:
            j = b.draft
            m = b.maps[j]
            row.update(
                positive_rows=int((m.max(1) >= 0.5).sum()),
                unique_addresses=len(set(m.argmax(1))),
                draft_B_links=int((z["layouts"][1, m.argmax(1)] == np.arange(6)).sum()),
                draft_moved=int((m.argmax(1) != z["mapsban"][j].argmax(1)).sum()),
                draft_C_links=int(
                    (z["layouts"][2, z["mapsban"][j].argmax(1)] == np.arange(6)).sum()
                ),
            )
        data.append(row)
    buf = io.StringIO()
    w = csv.DictWriter(
        buf,
        fieldnames=list(dict.fromkeys(k for row in data for k in row)),
        lineterminator="\n",
    )
    w.writeheader()
    w.writerows(data)
    return {"lives.csv": buf.getvalue(), "session.json": session}


if __name__ == "__main__":
    assert report() == Path("summary.json").read_text()
    for name, value in files().items():
        if Path(name).exists():
            assert Path(name).read_text() == value
        else:
            Path(name).write_text(value)
    print("summary, observed feedback, weights, prefixes, checkpoint, table OK")
