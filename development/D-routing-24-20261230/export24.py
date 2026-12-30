"""Portable H24 routing tables. Hidden labels below are for evaluation only."""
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
        s, b = d["bounds"][i]
        for w, world in enumerate(d["worlds"]):
            prev = 0
            stock = 16
            for t in range(48):
                q = d["route"][i, w, t]
                act = d["action"][i, w, t, 0]
                diag = d["diag"][i, w, t]
                message = diag[q[0]-2] if q[0] >= 2 else -1
                stock -= int(q[0] >= 2)
                yield [panel, seed, line, d["width"][i], s, b, world, t, d["cause"][i, w, t],
                       d["cue"][i, w, t], *diag, *d["reliability"][i, w, t], *d["pred"][i, w, t],
                       message, stock, prev, act, d["loss"][i, w, t, act], d["J"][i, w, t, 0], *q]
                prev = act


def export(root, out, dest):
    summary = json.loads((out / "summary.json").read_text())
    dest.mkdir(exist_ok=False)
    windows, choices, lines, tests = [], [], [], []
    names = ["X", "C", "R", *summary["test"]["main"], *summary["test"]["controls"]]
    with np.load(out / "paired.npz", allow_pickle=False) as archive:
        for panel in ("test", "confirm"):
            path = root / (panel + ".npz")
            assert summary["inputs"][path.name] == sha256(path.read_bytes()).hexdigest()
            with np.load(path, allow_pickle=False) as data:
                d = dict(data)
            a = {k.split("_", 1)[1]: archive[k] for k in archive if k.startswith(panel+"_")}
            np.testing.assert_array_equal(a["seeds"], d["seeds"])
            write_csv(dest / (panel+".csv.gz"),
                      ["panel", "seed", "line", "width", "s", "b", "world", "t", "cause",
                       "cue", "diag_A", "diag_B", "rel_cue", "rel_A", "rel_B",
                       "pred_cue", "pred_A", "pred_B", "message", "stock_after", "prev",
                       "action", "mse", "J", *summary["modes"]], decisions(panel, d))
            for i, ids in enumerate(a["seeds"]):
                lines.append([panel, *ids, d["width"][i], *a["bounds"][i], *[a[k][i] for k in names]])
            for group in ("main", "controls", "without_margin"):
                for k, item in summary[panel][group].items():
                    tests.append([panel, group, k, item["mean"], item["low"], item["high"], item["p"],
                                  item.get("holm", ""), item.get("passed", ""), item["positive"],
                                  item["negative"], *item["series"]])
            for w, world in enumerate(summary["worlds"]):
                for j, mode in enumerate(summary["modes"]):
                    for z, period in enumerate(summary["periods"]):
                        length = a["lengths"][:, z]
                        spent, nA, ok, wrong, changed, mse, J = [
                            a[k][:, w, z, j] for k in ("spent", "A", "right", "wrong", "changed", "mse", "J")]
                        buy = spent * .0006 / length
                        move = changed * .00025 / length
                        np.testing.assert_allclose(mse + buy + move, J, rtol=0., atol=1e-14)
                        windows.append([panel, world, mode, period, length.mean(), spent.mean(), nA.mean(),
                                        (spent-nA).mean(), ok.mean(), wrong.mean(), (spent-ok-wrong).mean(),
                                        changed.mean(), mse.mean(), buy.mean(), move.mean(), J.mean()])
                    for k, stage in enumerate(("s", "b")):
                        for pos in range(3):
                            q = a["early"][:, w, k, pos, j]
                            wait = a["ticks"][:, k, pos] - a["bounds"][:, k]
                            choices.append([panel, world, mode, stage, pos+1, wait.mean(), int((q == 2).sum()),
                                            int((q == 3).sum()), int((q < 2).sum())])
    write_csv(dest / "contrasts.csv", ["panel", "seed", "line", "width", "s", "b", *names], lines)
    write_csv(dest / "tests.csv", ["panel", "family", "contrast", "mean", "low", "high", "p", "holm",
                                    "passed", "positive", "negative", "series1", "series2", "series3", "series4"], tests)
    write_csv(dest / "windows.csv", ["panel", "world", "mode", "period", "steps", "spent", "A", "B",
                                      "right", "wrong", "equal", "changed", "mse", "buy_fee", "change_fee", "J"], windows)
    write_csv(dest / "choices.csv", ["panel", "world", "mode", "event", "position", "lag", "A", "B", "skip"], choices)


if __name__ == "__main__":
    if len(sys.argv) != 4 or not __debug__:
        raise SystemExit("python3 -B export24.py LIFE_RESULTS RESULTS NEW_TABLES")
    export(*map(Path, sys.argv[1:]))
