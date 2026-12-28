"""Exploratory post-hoc archive audit. This does not change preregistered scores."""

import csv
from io import StringIO
from pathlib import Path
import numpy as np
from agent15 import predict, rng, loss
from world15 import SEEDS, law


def states(values):
    i = 0
    while i < len(values):
        t, n = map(int, values[i : i + 2])
        keys = tuple(map(int, values[i + 2 : i + 2 + n]))
        i += 2 + n
        length = 2 * (4 + 2 * n)
        yield t, keys, values[i : i + length].reshape(-1, 2)
        i += length
    assert i == len(values)


def evaluate():
    out = StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(
        [
            "series",
            "seed",
            "return_step",
            "order",
            "activation_step",
            "anchor",
            "anchor_order",
            "first_seen_in_archive",
            "nearest_order",
            "mse_at_return",
            "mse_at_anchor",
        ]
    )
    for series, offset in (("raw", 4000), ("recent", 6000)):
        for start in SEEDS:
            with np.load(Path(series) / f"open{start}.npz") as f:
                for i in range(10):
                    seed = start + offset + i
                    orders = f[f"{i}_orders"]
                    cuts = f[f"{i}_cuts"]
                    labels = np.repeat(orders, np.diff(cuts))
                    params = {t: (keys, c) for t, keys, c in states(f[f"{i}_weights"])}
                    test = rng(seed, 178).uniform(-1, 1, (256, 4))
                    means = {d: law(seed, d, test) for d in np.unique(orders)}
                    saved = {}
                    calls = []
                    for group, t, alarm, k, anchor, key in f[f"{i}_events"]:
                        if group != 0:
                            continue
                        if k > 0:
                            saved[k] = (t, anchor)
                        if key > 0:
                            archived, a = saved[key]
                            keys, c = params[a]
                            p = predict(test, keys, c)
                            errs = {d: loss(p, mean) for d, mean in means.items()}
                            calls.append(
                                (
                                    t,
                                    a,
                                    labels[a],
                                    archived,
                                    min(errs, key=errs.get),
                                    errs[labels[t]],
                                    errs[labels[a]],
                                )
                            )
                    for j, d in enumerate(orders):
                        if d in orders[:j]:
                            matched = [
                                row for row in calls if cuts[j] <= row[0] < cuts[j] + 24
                            ]
                            if not matched:
                                matched = [[-1] * 7]
                            for row in matched:
                                w.writerow([series, seed, cuts[j], d, *row])
    return out.getvalue()


def summarize(text):
    rows = list(csv.DictReader(StringIO(text)))
    for series in ("raw", "recent"):
        groups = {}
        for r in rows:
            if r["series"] == series:
                groups.setdefault((r["seed"], r["return_step"]), []).append(r)

        def number(fn):
            return sum(
                any(fn(r) for r in g if int(r["activation_step"]) >= 0)
                for g in groups.values()
            )

        print(
            series,
            len(groups),
            "any",
            number(lambda r: True),
            "anchor",
            number(lambda r: r["anchor_order"] == r["order"]),
            "nearest",
            number(lambda r: r["nearest_order"] == r["order"]),
            "low error",
            number(lambda r: float(r["mse_at_return"]) < 0.025),
            "nearest with previous archive",
            number(
                lambda r: r["nearest_order"] == r["order"]
                and int(r["first_seen_in_archive"]) < int(r["return_step"])
            ),
        )


if __name__ == "__main__":
    text = evaluate()
    Path("retrieval.csv").write_text(text)
    summarize(text)
