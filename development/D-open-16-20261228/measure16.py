"""Preregistered per-training and descriptive aggregate reports."""

from pathlib import Path
import json
import numpy as np
from agent16 import GROUPS, RATE, rng
from world16 import MODES, SEEDS
from trial16 import METRICS, FIELDS


def data(folder, seed, mode):
    with np.load(folder / f"{mode}{seed}.npz", allow_pickle=False) as f:
        return [
            np.stack([f[f"{i}_{k}"] for i in range(12)]) for k in ("metrics", "exam")
        ]


def summarize(m, e, seed, mode):
    idx = rng(seed, 195).integers(len(m), size=(5000, len(m)))

    def diff(x, y):
        d = y - x
        lo, hi = np.quantile(d[idx].mean(1), [0.025, 0.975])
        return dict(
            gain=float(d.mean()),
            lo=float(lo),
            hi=float(hi),
            relative=float(d.mean() / y.mean()) if y.mean() else None,
        )

    a = {k: m[:, :, i] for i, k in enumerate(METRICS)}
    b = {k: e[:, :, :, i] for i, k in enumerate(FIELDS)}
    out = {}
    for i, name in enumerate(GROUPS):
        vals = {k: float(v[:, i].mean()) for k, v in a.items()}
        for k in ("alarms", "detected", "used", "skips", "steps"):
            vals[k] = int(a[k][:, i].sum())
        for k in ("peak", "max_width"):
            vals[k] = int(a[k][:, i].max())
        vals["fraction"] = vals["used"] / (RATE * vals["steps"])
        if e.shape[2]:
            for k, v in b.items():
                vals[k] = (
                    float(v[:, i].mean())
                    if k.startswith(("delta", "mse"))
                    else int(v[:, i].sum())
                )
            vals["precision"] = (
                vals["correct"] / vals["borrowed"] if vals["borrowed"] else None
            )
            vals["comparisons"] = {
                k: diff(a[k][:, 0], a[k][:, i])
                for k in ("life", "early", "late", "return32")
            }
        else:
            for k in ("early", "late", "return32"):
                vals.pop(k)
        out[name] = vals
    if mode == "mix":
        v = out["learned"]
        n = len(m) * 6
        scores = [out[k]["comparisons"]["early"] for k in ("scratch", "whole", "blind")]
        out["criteria"] = dict(
            selection=bool(
                v["precision"]
                and v["precision"] >= 0.9
                and v["kept"] >= 0.65 * 2 * n
                and v["stale"] <= 0.1 * n
            ),
            assembly=v["assembled"] >= 0.5 * n,
            benefit=all(d["relative"] >= 0.1 and d["lo"] > 0 for d in scores),
            vs_heuristic=out["heuristic"]["comparisons"]["early"]["lo"] > 0,
        )
    if mode == "link":
        out["link_supported"] = (
            out["learned"]["useful_edge"] >= 3 * len(m)
            and out["no_link"]["comparisons"]["late"]["lo"] > 0
        )
    return out


def report(folder=Path("raw")):
    result = {str(s): {} for s in (*SEEDS, "pooled")}
    for mode in MODES:
        all_data = []
        for seed in SEEDS:
            m, e = data(folder, seed, mode)
            result[str(seed)][mode] = summarize(m, e, seed, mode)
            all_data.append((m, e))
        result["pooled"][mode] = summarize(
            *[np.concatenate(v) for v in zip(*all_data)], 16, mode
        )
    return json.dumps(result, indent=2, allow_nan=False) + "\n"


if __name__ == "__main__":
    with Path("summary.json").open("x") as f:
        f.write(report())
