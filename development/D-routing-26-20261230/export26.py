"""Portable H26 routing tables. Hidden labels below are for evaluation only."""
import csv
import gzip
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import sys

import numpy as np


def write_csv(path, head, rows):
    buf = StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(head)
    writer.writerows(rows)
    text = buf.getvalue().encode("utf-8")
    print(path.name, text.count(b"\n")-1, "rows")
    path.write_bytes(gzip.compress(text, mtime=0) if path.suffix == ".gz" else text)


def decisions(panel, d, a):
    for i, (seed, line) in enumerate(d["seeds"]):
        for w, world in enumerate(d["worlds"]):
            for t in range(8):
                ix = i, w, t
                q = d["check"][ix]
                answers = d["answer"][ix]
                yield [panel, seed, line, d["width"][i], world, t, d["fault"][ix],
                       d["old"][ix], d["cause"][ix], d["cue"][ix], d["sensor"][ix],
                       *answers, *d["offers"][ix], d["missing"][ix], *d["scores"][ix],
                       *d["fork_J"][ix], *d["fork_verdict"][ix], a["restricted"][ix],
                       int(a["requested"][ix]), int(a["opportunity"][ix]), a["gap"][ix], a["delta"][ix],
                       a["diagnostic_gain"][ix], *q, *answers[q], *d["route"][ix], *d["action"][ix], *d["verdict"][ix], *d["J"][ix]]


def export(root, out, dest):
    summary = json.loads((out / "summary.json").read_text())
    dest.mkdir(exist_ok=False)
    worlds, choices, lines, tests, pairs = [], [], [], [], []
    names = [*summary["test"]["main"], *summary["test"]["controls"]]
    modes = summary["modes"]
    with np.load(out / "paired.npz", allow_pickle=False) as archive:
        for panel in ("test", "confirm"):
            path = root / (panel + ".npz")
            assert summary["inputs"][path.name] == sha256(path.read_bytes()).hexdigest()
            with np.load(path, allow_pickle=False) as data:
                d = dict(data)
            a = {k.split("_", 1)[1]: archive[k] for k in archive if k.startswith(panel+"_")}
            np.testing.assert_array_equal(a["seeds"], d["seeds"])
            write_csv(dest / (panel+".csv.gz"),
                      ["panel", "seed", "line", "width", "world", "t", "fault", "old", "cause",
                       "cue", "sensor", "repeat", "archive", "current", "offer0", "offer1", "missing",
                       "score0", "score1", "score2", "J0", "J1", "J2", "verdict0", "verdict1", "verdict2",
                       "restricted", "requested", "opportunity", "gap", "delta", "diagnostic_gain",
                       *[f"{k}_{j}" for k in ("check", "answer", "route", "action", "verdict", "J")
                         for j in modes]], decisions(panel, d, a))
            for i, ids in enumerate(a["seeds"]):
                lines.append([panel, *ids, d["width"][i], *[a[k][i] for k in names], *a["weighted"][i]])
                pairs.append([panel, *ids, *[a[k][i] for k in ("rate", "available", "found", "selective", "local")]])
            for group in ("main", "controls", "without_margin"):
                for k, item in summary[panel][group].items():
                    tests.append([panel, group, k, item["mean"], item["low"], item["high"], item["p"],
                                  item.get("holm", ""), item.get("passed", ""), item["positive"],
                                  item["negative"], *item["series"]])
            for w, world in enumerate(summary["worlds"]):
                X, A, delta, diag = [a[k][:, w] for k in ("requested", "opportunity", "delta", "diagnostic_gain")]
                for t in range(8):
                    for question in range(3):
                        mask = d["missing"][:, w, t] == question
                        x, possible, g, update = [arr[mask, t] for arr in (X, A, delta, diag)]
                        choices.append([panel, world, t, question, mask.sum(), x.sum(), possible.sum(), (x & possible).sum(),
                                        (g > 1e-12).sum(), (g < -1e-12).sum(), (x & (abs(g) <= 1e-12)).sum(),
                                        (update > 0).sum(), (update < 0).sum(), g.sum()])
                for j, mode in enumerate(modes):
                    mse, J, changed = [a[k][:, w, j].mean() for k in ("mse", "J", "changed")]
                    checks = a["choices"][:, w, j].mean(axis=0)
                    assert checks.sum() == 8
                    fee = changed*.00025/8
                    np.testing.assert_allclose(mse + .0012 + fee, J, rtol=0., atol=1e-14)
                    worlds.append([panel, world, mode, 16, *checks, changed, mse, .0012, fee, J])
    write_csv(dest / "contrasts.csv", ["panel", "seed", "line", "width", *names, *["J_"+m for m in modes]], lines)
    write_csv(dest / "pairs.csv", ["panel", "seed", "line", "rate", "available", "found", "selective", "local"], pairs)
    write_csv(dest / "tests.csv", ["panel", "family", "contrast", "mean", "low", "high", "p", "holm",
                                    "passed", "positive", "negative", "series1", "series2", "series3", "series4"], tests)
    write_csv(dest / "worlds.csv", ["panel", "world", "mode", "paid", "repeat", "archive", "current",
                                     "changed", "mse", "buy_fee", "change_fee", "J"], worlds)
    write_csv(dest / "choices.csv", ["panel", "world", "t", "missing", "n", "requested", "opportunity",
                                      "found", "benefit", "harm", "tie", "fixed", "spoiled", "sum_delta"], choices)


if __name__ == "__main__":
    if len(sys.argv) != 4 or not __debug__:
        raise SystemExit("python3 -B export26.py LIFE_RESULTS RESULTS NEW_TABLES")
    export(*map(Path, sys.argv[1:]))
