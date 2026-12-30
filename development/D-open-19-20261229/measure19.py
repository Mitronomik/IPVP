"""Prespecified comparisons. Paired bootstrap over whole streams."""

from pathlib import Path
import json
import numpy as np
from agent19 import GROUPS, RATE, rng
from trial19 import FIELDS, EXAM
from world19 import SEEDS, MODES


def data(folder, seed, mode):
    with np.load(folder / f"{mode}{seed}.npz") as f:
        return [
            np.stack([f[f"{i}_{key}"] for i in range(len(f.files) // 11)])
            for key in ("metrics", "exam")
        ]


def ci(x, idx):
    lo, hi = np.quantile(x[idx].mean(1), [0.025, 0.975])
    return [float(x.mean()), float(lo), float(hi)]


def analyze(m, e, seed):
    idx = rng(seed, 415).integers(len(m), size=(5000, len(m)))
    d = {k: m[:, :, i] for i, k in enumerate(FIELDS)}
    out = {}
    for p, name in enumerate(GROUPS):
        v = {k: float(u[:, p].mean()) for k, u in d.items()}
        for k in (
            "spent",
            "steps",
            "skips",
            "alarms",
            "detected",
            "programs",
            "uses",
            "created",
            "refined",
            "updates",
        ):
            v[k] = int(d[k][:, p].sum())
        for k in ("peak", "max_width", "max_depth"):
            v[k] = int(d[k][:, p].max())
        v["fraction"] = v["spent"] / (RATE * v["steps"])
        v["gain"] = ci(d["early"][:, p] - d["early"][:, 0], idx)
        v["relative"] = v["gain"][0] / v["early"]
        out[name] = v
    if e.shape[1] > 1:
        late = e[:, -8:, :]
        checks = {
            k: int(late[:, :, EXAM.index(k)].sum())
            for k in ("compound", "called", "prior", "rebound", "exact", "strict")
        }
        checks["lives"] = int((d["programs"][:, 0] >= 2).sum())
        checks["n"] = 8 * len(m)
        out["exam"] = checks
        a, b = out["library"], out["fresh"]
        out["criteria"] = dict(
            reuse=checks["lives"] >= 0.8 * len(m)
            and checks["strict"] >= 0.25 * checks["n"],
            benefit=all(
                out[k]["relative"] >= 0.05 and out[k]["gain"][1] > 0
                for k in ("fresh", "random")
            )
            and a["life"] <= 1.05 * b["life"],
            cost=a["spent"] <= 1.2 * b["spent"],
            rank=out["recent"]["gain"][1] > 0,
        )
    return out


def report(folder=Path("raw")):
    out = {str(s): {} for s in (*SEEDS, "pooled")}
    for mode in MODES:
        all_rows = []
        for seed in SEEDS:
            z = data(folder, seed, mode)
            out[str(seed)][mode] = analyze(*z, seed)
            all_rows.append(z)
        out["pooled"][mode] = analyze(*[np.concatenate(v) for v in zip(*all_rows)], 19)
    return json.dumps(out, indent=2, allow_nan=False) + "\n"


if __name__ == "__main__":
    with Path("summary.json").open("x") as f:
        f.write(report())
