"""Exact local replication check. No fitting to stored outcomes."""

import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import platform
import numpy as np
from study import trial
from cost import trial as ablation
from engine import MODES


def compare(rows):
    a = rows[0]
    if a["stage"] == "cost":
        other = ablation(a["seed"])
    else:
        other = trial((a["stage"], a["case"], a["seed"]))
    assert other == rows, (a["stage"], a["case"], a["seed"])
    return (
        len(rows),
        sum(len(r["trace"]) for r in rows),
        sum(len(r["checkpoints"]) for r in rows),
    )


def main():
    report = dict(python=platform.python_version(), numpy=np.__version__, exact={})
    with ProcessPoolExecutor(4) as pool:
        for stage in ["C", "M", "A", "R", "cost"]:
            size = 7 if stage == "cost" else len(MODES)
            runs = [json.loads(line) for line in gzip.open(stage + ".jsonl.gz")]
            tasks = [runs[i : i + size] for i in range(0, len(runs), size)]
            counts = list(pool.map(compare, tasks))
            report["exact"][stage] = dict(
                zip(["runs", "blocks", "snapshots"], map(sum, zip(*counts)))
            )
    print(report)
    Path("replay.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
