"""Exploratory one-action interventions. Future choices stay with the long policy."""

from pathlib import Path
from unittest.mock import patch
from copy import deepcopy
import numpy as np
from audit25 import replay, table
from agent25 import values, Agent
from trial25 import JOBS, Task


def study(seed, z, name, r, start, stop, logs):
    act = z["rows"][r, :, 0, 3]
    options = np.flatnonzero(act[start : stop - 47] >= 0)
    if not len(options):
        return [
            dict(
                seed=seed,
                case=name,
                step=-1,
                action=-1,
                long=-1,
                short=-1,
                wait=-1,
                estimate="",
                mse="",
                noisy_target="",
            )
        ]
    t = int(start + options[0])
    a = replay(seed, z, r, t)
    q = int(z["obs"][t, 2])
    ctx = a.info(q)
    x, valid, _, _, _ = ctx
    pred = values(a.weights, x)
    long = int(act[t])
    short = values([z[f"weights1_{i}"] for i in range(4)], x)
    short_choice = min(valid, key=lambda k: short[k])
    wait = Agent(seed, "wait").decide(ctx, 0.0)
    assert long == min(valid, key=lambda k: pred[k])
    result = []
    extra = {}
    for choice in valid:
        b = deepcopy(a)
        seq = []
        observed = []
        clean = []
        for i in range(t, t + 48):
            pos, _, q, base, u, v = z["obs"][i]
            if i == t:
                with patch.object(b, "decide", return_value=choice):
                    move = b.choose(int(q), u, v)
            else:
                move = b.choose(int(q), u, v)
            if choice == long:
                assert move == tuple(z["rows"][r, i, 0])
            rec = z["layouts"][z["worlds"][r, i], list(move[:2])]
            metrics = z["ledger"][i, rec].copy()
            for j, k in enumerate(rec):
                if np.isnan(metrics[j, 0]):
                    if (i, k) not in extra:
                        extra[i, k] = Task(seed, int(pos), z["words"].tolist()).read(k)
                    metrics[j] = extra[i, k]
            b.observe(metrics[:, 0], base)
            observed.append(min(1.0, metrics[0, 0] / max(0.01, base)))
            clean.append(metrics[0, 1])
            seq.append(move)
        result.append(
            dict(
                seed=seed,
                case=name,
                step=t,
                action=choice,
                long=long,
                short=short_choice,
                wait=wait,
                estimate=pred[choice],
                mse=np.mean(clean),
                noisy_target=np.mean(observed),
            )
        )
        logs[f"{seed}{name}{choice}"] = np.array(seq, np.int8)
    logs[f"{seed}{name}_extra"] = np.array(
        [[i, k, *loss] for (i, k), loss in sorted(extra.items())]
    ).reshape(-1, 4)
    return result


def main():
    rows = []
    for group in range(3):
        logs = {}
        for seed in JOBS[group * 10 : group * 10 + 10]:
            with np.load(f"raw/life{seed}.npz") as f:
                z = dict(f)
            start, end, stop = z["cuts"][4:]
            for r, name in enumerate(("C", "T", "D", "B", "F")):
                rows.extend(study(seed, z, name, r, start, end, logs))
            rows.extend(study(seed, z, "R", 0, end, stop, logs))
        path = Path(f"forks{group}.npz")
        if path.exists():
            with np.load(path) as f:
                assert set(logs) == set(f.files)
                for k, v in logs.items():
                    np.testing.assert_array_equal(v, f[k], strict=True)
        else:
            np.savez_compressed(path, **logs)
    table("forks.csv", rows)
    for name in "CTDBFR":
        cases = [
            [
                row
                for row in rows
                if row["case"] == name and row["seed"] == seed and row["step"] >= 0
            ]
            for seed in JOBS
        ]
        cases = [c for c in cases if c]
        scores = []
        for policy in ("long", "short", "wait"):
            scores.append(
                np.array(
                    [
                        next(a["mse"] for a in c if a["action"] == a[policy])
                        for c in cases
                    ]
                )
            )
        best = np.array([min(a["mse"] for a in c) for c in cases])
        print(
            name,
            len(cases),
            [round(float(s.mean()), 6) for s in scores],
            [int((s == best).sum()) for s in scores],
            round(float(best.mean()), 6),
        )


if __name__ == "__main__":
    main()
