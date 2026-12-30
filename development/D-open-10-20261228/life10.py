"""Integration trial. Agents use only training observations and returned actions."""

from pathlib import Path
import argparse
import json
import numpy as np
from integrated10 import Agent, MODES, loss
from lab10 import SEEDS, draw, PRICE, BUDGET

KINDS = ("gap", "curved_gap")
BLOCKS = 16
KEYS = (
    "before",
    "after",
    "proposal",
    "accepted",
    "validation",
    "alternative",
    "queries",
    "memory",
    "cost",
    "params",
    "active_links",
    "exam",
    "keep_exam",
    "useful",
)


def block(seed, kind, t):
    z = draw(seed, "gap", t)
    if kind == "curved_gap":
        from lab10 import response

        for x, y in (("x", "y"), ("menu", "reveal"), ("test", "target")):
            z[y] += response(z[x], z["law"], True) - response(z[x], z["law"], False)
    return z


def act(a, z, replay=None):
    a.begin(z["x"], z["y"], z["menu"])
    if replay is None:
        while (j := a.request()) is not None:
            a.receive(j, z["reveal"][j])
    else:
        for j in replay:
            a.receive(j, z["reveal"][j])
    row, keep = a.close()
    row["exam"] = loss(a.model, z["test"], z["target"])
    row["keep_exam"] = loss(keep, z["test"], z["target"])
    row["useful"] = int(
        row["after"] > row["before"] and row["exam"] <= 0.98 * row["keep_exam"]
    )
    return [row[k] for k in KEYS]


def as_json(obj):
    return json.dumps(
        obj, default=lambda v: v.tolist(), sort_keys=True, separators=(",", ":")
    )


def resume(seed, kind, network, queries, steps):
    a = Agent(seed, network)
    for t in range(steps):
        act(a, block(seed, kind, t))
        assert a.queries == queries[t, : len(a.queries)].tolist()
        assert len(a.queries) == (queries[t] >= 0).sum()
    return a


def run(seed, network):
    seeds = np.arange(seed + 8000, seed + 8016)
    shape = (len(seeds), len(KINDS), BLOCKS)
    rows = np.zeros(shape + (len(MODES), len(KEYS)))
    actions = np.full(shape + (BUDGET,), -1, np.int8)
    scores = np.full(shape + (BUDGET,), np.nan)
    finals = []
    for i, s in enumerate(seeds):
        for j, kind in enumerate(KINDS):
            group = [Agent(int(s), network, mode) for mode in MODES]
            for t in range(BLOCKS):
                z = block(int(s), kind, t)
                a = group[0]
                rows[i, j, t, 0] = act(a, z)
                actions[i, j, t, : len(a.queries)] = a.queries
                scores[i, j, t, : len(a.values)] = a.values
                for m, other in enumerate(group[1:], 1):
                    rows[i, j, t, m] = act(other, z, a.queries)
                    np.testing.assert_array_equal(other.x, a.x)
                    np.testing.assert_array_equal(other.y, a.y)
                if t == 7:
                    a = Agent.load(a.state(), network)
                    group[0] = a
            finals.append(as_json([a.model.serial() for a in group]))
    return dict(
        seeds=seeds,
        rows=rows,
        queries=actions,
        scores=scores,
        models=np.array([v.encode() for v in finals]).reshape(shape[:2]),
        keys=np.array(KEYS),
        modes=np.array(MODES),
        price=PRICE,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    folder = parser.parse_args().out
    folder.mkdir(exist_ok=False)
    for seed in SEEDS:
        with np.load(f"raw/{seed}.npz") as f:
            s = {k: f[k] for k in ("mu", "sd", "a", "b", "c", "e")}
        target = folder / f"{seed}.npz"
        np.savez_compressed(target, **run(seed, s))
        print(target, target.stat().st_size, flush=True)
