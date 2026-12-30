"""Run one stage in an empty directory. Each line in a gzip file is one run."""

import json
import gzip
import sys
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from engine import Agent, MODES, commands, simulate, workshop, split, rng

CASES = ("stable", "noise", "scarce", "switch")


def plan(stage):
    if stage == "C":
        return [(stage, w, s) for s in range(1101, 1109) for w in CASES]
    return [
        (stage, w, s)
        for s in range(3101 if stage == "R" else 2101, 3109 if stage == "R" else 2109)
        for w in (["M", "A"] if stage == "R" else [stage])
    ]


def exam(seed, i, k, case, novel=False):
    p, v, u = commands(seed, i, 48, 100 + 2 * k + int(novel))
    u = u[:, 0]
    items = workshop(seed, k, novel) if case not in CASES else []
    sw = case in CASES and k == 1
    other = u.copy()
    other[:, -1] *= -1
    return simulate(p, v, u, items, sw), simulate(p, v, other, items, sw)


def evaluate(m, d):
    (x, y), (xx, yy) = d
    pred = m.forward(x)[0]
    effect = m.forward(xx)[0][:, -1] - pred[:, -1]
    truth = yy[:, -1] - y[:, -1]
    return dict(
        mse=float(np.mean((pred - y) ** 2)),
        effect=float(np.mean((truth - effect) ** 2)),
        direction=float(np.mean(np.sign(effect) == np.sign(truth))),
        dominant=float(np.mean(np.argmax(abs(effect), 1) == np.argmax(abs(truth), 1))),
    )


def trial(args):
    stage, case, seed = args
    models = {mode: Agent(seed, mode) for mode in MODES}
    records = {
        mode: dict(
            stage=stage,
            case=case,
            seed=seed,
            mode=mode,
            initial=a.model.serial(),
            trace=[],
            checkpoints=[],
        )
        for mode, a in models.items()
    }
    for i in range(18 if stage == "C" else 30):
        middle = 6 <= i < 12
        level = int(middle and case == "switch") if stage == "C" else i // 6
        p, v, opts = commands(seed, i)
        idx = np.zeros(len(p), dtype=int)
        if case == "A":
            for mode, a in models.items():
                choice = a.explore(p, opts)
                if mode == "learned":
                    idx = choice
        u = opts[np.arange(len(idx)), idx]
        data = simulate(
            p,
            v,
            u,
            workshop(seed, level if stage != "C" else 0),
            case == "switch" and middle,
        )
        if middle and case == "noise":
            r = rng(seed, 60, i)
            mask = r.random(data[1].shape[:2]) < 0.2
            data[1][mask] = r.uniform(-1, 1, (mask.sum(), 2))
        train = split(data, 0, 4 if middle and case == "scarce" else 16)
        val = split(data, 16)
        digest = hashlib.sha256(b"".join(z.tobytes() for z in train + val)).hexdigest()
        current = exam(seed, i, level, case)
        panel = {level: current}
        if i % 6 >= 4:
            for j in range(
                2 if stage == "C" and case == "switch" and i >= 6 else level + 1
            ):
                if j != level:
                    panel[j] = exam(seed, i, j, case)
            if stage != "C":
                transfer = exam(seed, i, level if level else 1, case, True)
        for mode, a in models.items():
            row, pair = a.observe(train, val)
            row.update(
                level=level,
                experience=digest,
                choices=idx.tolist() if case == "A" else None,
            )
            if pair:
                new, base = pair
                row["pair"] = [base.loss(current[0]), new.loss(current[0])]
            if i % 6 >= 4:
                row["exam"] = {str(j): evaluate(a.model, d) for j, d in panel.items()}
                if stage != "C":
                    row["transfer"] = evaluate(a.model, transfer)
            records[mode]["trace"].append(row)
            if i % 6 == 5:
                records[mode]["checkpoints"].append(a.model.serial())
    for mode, a in models.items():
        records[mode]["final"] = a.state()
    return list(records.values())


def write_job(task):
    out, args = task
    rows = trial(args)
    _, case, seed = args
    f = out / f"{case}-{seed}.jsonl.gz"
    content = "".join(
        json.dumps(r, separators=(",", ":"), sort_keys=True, allow_nan=False) + "\n"
        for r in rows
    )
    f.write_bytes(gzip.compress(content.encode(), compresslevel=6, mtime=0))
    return f.name


if __name__ == "__main__":
    stage = sys.argv[1]
    assert stage in ("C", "M", "A", "R")
    dest = Path(sys.argv[2]) / stage
    dest.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(4) as pool:
        for name in pool.map(write_job, [(dest, t) for t in plan(stage)]):
            print(name, flush=True)
