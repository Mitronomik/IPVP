"""Preregistered thresholds. Resample complete paired streams, never individual steps."""

import json
from pathlib import Path
import numpy as np
from agent17 import ACTIONS, GROUPS, RATE, rng
from trial17 import FIELDS
from world17 import KINDS, SEEDS, MODES


def data(folder, seed, mode):
    with np.load(folder / f"{mode}{seed}.npz", allow_pickle=False) as f:
        return [
            np.stack([f[f"{i}_{key}"] for i in range(12)])
            for key in ("metrics", "early", "actions", "kinds")
        ]


def analyze(m, e, actions, kinds, seed):
    idx = rng(seed, 214).integers(len(m), size=(5000, len(m)))
    multiple = e.shape[-1] > 1

    def interval(x):
        lo, hi = np.quantile(x[idx].mean(1), [0.025, 0.975])
        return [float(x.mean()), float(lo), float(hi)]

    d = {k: m[:, :, i] for i, k in enumerate(FIELDS)}
    out = {}
    for p, group in enumerate(GROUPS[: m.shape[1]]):
        row = {k: float(v[:, p].mean()) for k, v in d.items()}
        for k in ("alarms", "detected", "skips", "used", "windows", "steps"):
            row[k] = int(d[k][:, p].sum())
        for k in ("max_width", "peak"):
            row[k] = int(d[k][:, p].max())
        row["fraction"] = row["used"] / (RATE * row["steps"])
        row["life_gain"] = interval(d["life"][:, p] - d["life"][:, 0])
        if multiple:
            row["gain"] = interval(d["early"][:, p] - d["early"][:, 0])
            row["relative"] = row["gain"][0] / row["early"]
            row["initial"] = float(e[:, p, 4:14].mean())
            row["by_kind"] = {
                kind: float(e[:, p, 14:][kinds[:, 14:] == k].mean())
                for k, kind in enumerate(KINDS)
                if k
            }
            if p < 4:
                row["choices"] = {
                    kind: actions[:, p, 14:][kinds[:, 14:] == k].sum(0).tolist()
                    for k, kind in enumerate(KINDS)
                    if k
                }
                row["shadow_ci"] = interval(d["shadow_gain"][:, p])
        else:
            row.pop("early")
        if p < 4:
            row["all_choices"] = dict(
                zip(ACTIONS, actions[:, p].sum(axis=(0, 1)).tolist())
            )
        out[group] = row
    if multiple:
        v = out["online"]
        out["criteria"] = dict(
            performance=out["frozen"]["relative"] >= 0.05
            and out["frozen"]["gain"][1] > 0
            and out["shuffled"]["gain"][1] > 0,
            mechanism=bool(
                v["shadow_ci"][1] > 0
                and v["changed"] >= 0.05
                and np.all(d["windows"][:, 0] > 0)
                and np.all(d["delta_a"][:, 0] > 0)
                and np.all(d["delta_v"][:, 0] > 0)
            ),
            retention=v["life"] <= 1.05 * out["frozen"]["life"],
        )
        for name in ("heuristic", "v07"):
            if name in out:
                out["criteria"][name] = out[name]["gain"][1] > 0
    return out


def report(folder=Path("raw")):
    out = {str(s): {} for s in (*SEEDS, "pooled")}
    for mode in MODES:
        all_data = []
        for seed in SEEDS:
            z = data(folder, seed, mode)
            out[str(seed)][mode] = analyze(*z, seed)
            all_data.append(z)
        out["pooled"][mode] = analyze(*[np.concatenate(v) for v in zip(*all_data)], 17)
    return json.dumps(out, indent=2, allow_nan=False) + "\n"


if __name__ == "__main__":
    with Path("summary.json").open("x") as f:
        f.write(report())
