"""Exploratory audit of delayed saves. Never changes the primary scores."""

import json
from pathlib import Path
import numpy as np
from agent16 import Graph
from world16 import SEEDS


def trace():
    result = []
    for folder in ("raw", "transfer"):
        for s in SEEDS:
            with np.load(f"{folder}/mix{s}.npz") as f:
                for i in range(12):
                    cuts = f[f"{i}_cuts"]
                    history = [
                        (t, Graph.load(g))
                        for t, g in json.loads(f[f"{i}_weights"].tobytes())
                    ]
                    for j in range(4, 10):
                        start = int(cuts[j])
                        g = next(g for t, g in reversed(history) if t <= start + 32)
                        for p, (k, a) in enumerate(zip(g.keys, g.src)):
                            if a <= start:
                                continue
                            t, h = next((t, h) for t, h in reversed(history) if t < a)
                            assert np.array_equal(h.block(h.keys.index(k)), g.block(p))
                            same = any(
                                q <= start
                                and k in old.keys
                                and np.array_equal(
                                    old.block(old.keys.index(k)), g.block(p)
                                )
                                for q, old in history
                            )
                            result.append(
                                dict(
                                    folder=folder,
                                    seed=s + (5000 if folder == "raw" else 8000) + i,
                                    section=j + 1,
                                    first_answer=start + 1,
                                    key=k,
                                    last_change=t,
                                    saved=a,
                                    preexisting=same,
                                )
                            )
    return json.dumps(result, indent=2) + "\n"


if __name__ == "__main__":
    data = trace()
    Path("late.json").write_text(data)
    for folder in ("raw", "transfer"):
        rows = [r for r in json.loads(data) if r["folder"] == folder]
        print(
            folder,
            len(rows),
            sum(r["preexisting"] for r in rows),
            sum(r["last_change"] < r["first_answer"] for r in rows),
        )
