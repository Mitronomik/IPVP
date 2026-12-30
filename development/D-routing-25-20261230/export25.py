"""Portable H25 routing tables. Hidden labels below are for evaluation only."""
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


def decisions(panel, d):
    for i, (seed, line) in enumerate(d["seeds"]):
        for w, world in enumerate(d["worlds"]):
            for t in range(8):
                ix = i, w, t
                q = d["check"][ix]
                answers = d["answer"][ix]
                yield [panel, seed, line, d["width"][i], world, t, d["fault"][ix],
                       d["old"][ix], d["cause"][ix], d["cue"][ix], d["sensor"][ix],
                       *answers, *q, *answers[q], *d["route"][ix], *d["action"][ix], *d["verdict"][ix], *d["J"][ix]]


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
                       "cue", "sensor", "repeat", "archive", "current",
                       *[f"{k}_{j}" for k in ("check", "answer", "route", "action", "verdict", "J")
                         for j in modes]], decisions(panel, d))
            for i, ids in enumerate(a["seeds"]):
                lines.append([panel, *ids, d["width"][i], *[a[k][i] for k in names], *a["weighted"][i]])
                for b in range(2):
                    pairs.append([panel, *ids, "AB"[b], *[int(a[k][i, b]) for k in "FGUV"]])
            for group in ("main", "controls", "without_margin"):
                for k, item in summary[panel][group].items():
                    tests.append([panel, group, k, item["mean"], item["low"], item["high"], item["p"],
                                  item.get("holm", ""), item.get("passed", ""), item["positive"],
                                  item["negative"], *item["series"]])
            for w, world in enumerate(summary["worlds"]):
                same = d["cue"][:, w] == d["sensor"][:, w]
                for j, mode in enumerate(modes):
                    mse, J, changed = [a[k][:, w, j].mean() for k in ("mse", "J", "changed")]
                    checks = a["choices"][:, w, j].mean(axis=0)
                    assert checks.sum() == 8
                    fee = changed*.00025/8
                    np.testing.assert_allclose(mse + .0012 + fee, J, rtol=0., atol=1e-14)
                    worlds.append([panel, world, mode, 16, *checks, changed, mse, .0012, fee, J,
                                   a["bad_verdict"][:, w, :, j].mean(), a["bad_class"][:, w, :, j].mean()])
                    for t in range(8):
                        match = same[:, t]
                        q = d["check"][:, w, t, j]
                        miss = [a[k][:, w, t, j].sum() for k in ("bad_verdict", "bad_class")]
                        choices.append([panel, world, mode, t, int((~match).sum()), *np.bincount(q[~match], minlength=3),
                                        int(match.sum()), *np.bincount(q[match], minlength=3), *miss,
                                        d["J"][:, w, t, j].mean()])
    write_csv(dest / "contrasts.csv", ["panel", "seed", "line", "width", *names, *["J_"+m for m in modes]], lines)
    write_csv(dest / "pairs.csv", ["panel", "seed", "line", "orientation", "F", "G", "U", "V"], pairs)
    write_csv(dest / "tests.csv", ["panel", "family", "contrast", "mean", "low", "high", "p", "holm",
                                    "passed", "positive", "negative", "series1", "series2", "series3", "series4"], tests)
    write_csv(dest / "worlds.csv", ["panel", "world", "mode", "paid", "repeat", "archive", "current",
                                     "changed", "mse", "buy_fee", "change_fee", "J", "bad_verdict", "bad_class"], worlds)
    write_csv(dest / "choices.csv", ["panel", "world", "mode", "t", "conflict", "repeat_conflict", "archive_conflict",
                                      "current_conflict", "agreement", "repeat_agree", "archive_agree", "current_agree",
                                      "bad_verdict", "bad_class", "J"], choices)


if __name__ == "__main__":
    if len(sys.argv) != 4 or not __debug__:
        raise SystemExit("python3 -B export25.py LIFE_RESULTS RESULTS NEW_TABLES")
    export(*map(Path, sys.argv[1:]))
