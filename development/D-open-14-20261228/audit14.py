"""Recompute summaries and audit every selected bank transition independently."""

from pathlib import Path
import sys
import numpy as np
from agent14 import PREV, Agent, block
from lab14 import SEEDS, draw
from demo14 import play, SNAP
from measure14 import report
from roles14 import summary

sys.path.append(str(PREV.parents[1] / "tools"))
from verify import verify  # noqa: E402


def check(seed):
    with np.load(f"raw/life{seed}.npz") as f:
        d = {k: f[k] for k in f.files}
    for lidx, rows in enumerate(d["rows"][:, 0]):
        bank = set()
        routes = []
        for t, r in enumerate(rows):
            route = d["route"][lidx, t]
            ids = [int(k) for k in route if np.isfinite(k)]
            assert len(ids) == r[0]
            if r[1]:
                assert len(ids) == 1 and ids[0] not in bank
                bank.add(ids[0])
            assert set(ids) <= bank
            routes.append(ids)
            if r[2]:
                i, j, new = map(int, d["merge_ids"][lidx, t])
                assert {i, j} <= bank and new not in bank
                val = d["merge_val"][lidx, t]
                assert bool(r[3]) == bool(
                    np.nanmax(val) <= 0.010 and np.nanmean(val) <= 0.003
                )
                if r[3]:
                    bank -= {i, j}
                    bank.add(new)
                    for k, old in enumerate(routes):
                        if set(old) & {i, j}:
                            routes[k] = [p for p in old if p not in (i, j)] + [new]
            assert len(bank) == r[5]
        for i, ids in enumerate(routes):
            assert ids == [int(k) for k in d["final_route"][lidx, i] if np.isfinite(k)]
            assert set(ids) <= bank
    print(seed, len(d["rows"]), "lives verified")


def ranks():
    results = []
    for seed in SEEDS:
        for s in range(seed + 1, seed + 49):
            x = draw(s, 0, ())[0][0]
            z = np.hstack([block(x, w) for w in Agent(s, "large").bank.values()])
            results.append(
                [s, int(np.linalg.matrix_rank(z[:, :8])), int(np.linalg.matrix_rank(z))]
            )
    return "seed,rank2,rank3\n" + "".join(
        ",".join(map(str, row)) + "\n" for row in results
    )


if __name__ == "__main__":
    assert ranks() == Path("ranks.csv").read_text()
    for directory in (PREV, Path(__file__).resolve().parent):
        print(directory.name, verify(directory / "SHA256SUMS"), "verified")
    assert report() == Path("summary.json").read_text()
    assert summary(Path("roles")) == Path("roles/summary.json").read_text()
    assert play() == SNAP.read_text()
    play(True)
    for seed in SEEDS:
        check(seed)
