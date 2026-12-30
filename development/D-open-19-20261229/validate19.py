"""Recompute the supplementary tables and audit temporal ordering for every strict hit."""

import csv
import io
from pathlib import Path
from xml.etree import ElementTree
import numpy as np
from audit19 import check, load
from chart19 import chart
from details19 import detail
from order19 import report
from transfer19 import menus
from world19 import SEEDS, World


def validate():
    table, books = detail()
    assert Path("cases.csv").read_text() == table
    assert Path("books.json").read_text() == books
    assert Path("effects.svg").read_text() == chart()
    ElementTree.parse("effects.svg")
    assert report() == Path("order/summary.json").read_text()
    rows = list(csv.DictReader(io.StringIO(table)))
    count = 0
    for s in SEEDS:
        with np.load(f"order/paired{s}.npz") as f, np.load(f"raw/mixed{s}.npz") as raw:
            for i, (own, *_) in enumerate(menus(s)):
                seed = s + 100 + i
                world = World(seed)
                selected = [r for r in rows if int(r["seed"]) == seed]
                assert len(selected) == len(world.rules) == 20
                decisions = {
                    t: (word, axis, origin, opts)
                    for t, word, axis, origin, opts in load(raw, f"{i}_decisions")
                }
                for j, r in enumerate(selected):
                    if float(r["strict"]):
                        t = int(r["activated"])
                        assert (
                            int(r["saved"]) <= world.cuts[j] < t <= world.cuts[j] + 32
                        )
                        w, axis, origin, opts = decisions[t]
                        assert w == r["active"] and origin == opts[w] == "stored"
                        assert axis != int(r["axis_first"])
                        assert (
                            min(float(r["single"]), float(r["deleted"]))
                            - float(r["mse"])
                            >= 0.02
                        )
                z = {k.split("_", 1)[1]: f[k] for k in f.files if k.startswith(f"{i}_")}
                reverse = [w[::-1] for w in own]
                count += check(World(s + 1300 + i, source=seed), z, [own, reverse])
    print("order arrays", count, "sections", len(rows))


if __name__ == "__main__":
    validate()
