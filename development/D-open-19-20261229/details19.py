"""Descriptive audit of the shortlist bottleneck and concrete origins, outside training."""

import csv
import io
import json
from pathlib import Path
import numpy as np
from audit19 import load
from trial19 import EXAM
from world19 import SEEDS, World
from transfer19 import menus


def detail():
    out = io.StringIO()
    wr = csv.writer(out, lineterminator="\n")
    wr.writerow(
        [
            "seed",
            "section",
            "law",
            "axis",
            "active",
            "axis_now",
            "activated",
            "origin",
            "saved",
            "axis_first",
            "known",
            "offered",
            "retrieved",
            "prefix",
            "birth_method",
            *EXAM[2:],
        ]
    )
    books = {}
    for seed in SEEDS:
        actions = menus(seed)
        with np.load(f"raw/mixed{seed}.npz") as f:
            for i in range(10):
                w = World(seed + 100 + i)
                z = {k.split("_", 1)[1]: f[k] for k in f.files if k.startswith(f"{i}_")}
                history = load(z, "graphs")
                decisions = load(z, "decisions")
                d = {
                    t: (word, axis, origin) for t, word, axis, origin, opts in decisions
                }
                born = {
                    word: (t, axis, d[when][2])
                    for t, when, word, axis, gain, new in load(z, "feedback")
                    if new
                }
                books[str(w.seed)] = dict(
                    own=actions[i][0],
                    matched=actions[i][1],
                    donor=actions[i][2],
                    hidden=w.words,
                    first_save=born,
                )
                for j, row in enumerate(z["exam"]):
                    start = int(w.cuts[j])
                    t, g = next((t, g) for t, g in reversed(history) if t <= start + 32)
                    word, axis, origin = d.get(t, ("", -1, "reset"))
                    law, key = w.rules[j][:2]
                    when, old_axis, method = born.get(word, (0, -1, ""))
                    before = law in born and born[law][0] <= start
                    opts = [
                        opts
                        for step, _, _, _, opts in decisions
                        if start < step <= start + 32
                    ]
                    offered = any(law in q for q in opts)
                    stored = any(q.get(law) == "stored" for q in opts)
                    wr.writerow(
                        [
                            w.seed,
                            j + 1,
                            law,
                            key,
                            word,
                            axis,
                            t,
                            origin,
                            when,
                            old_axis,
                            int(before),
                            int(offered),
                            int(stored),
                            int(word.startswith(law)),
                            method,
                            *row[2:],
                        ]
                    )
    return out.getvalue(), json.dumps(books, indent=2, allow_nan=False) + "\n"


if __name__ == "__main__":
    table, text = detail()
    Path("cases.csv").write_text(table)
    Path("books.json").write_text(text)
    rows = [r for r in csv.DictReader(io.StringIO(table)) if int(r["section"]) > 12]
    for s in SEEDS:
        selected = [r for r in rows if int(r["seed"]) // 100 == s // 100 + 1]
        print(
            s,
            [
                sum(float(r[k]) for r in selected)
                for k in ("known", "offered", "retrieved", "exact", "strict")
            ],
        )
    print(next(r for r in rows if float(r["strict"])))
