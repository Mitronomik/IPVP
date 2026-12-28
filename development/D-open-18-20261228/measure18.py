"""Preregistered paired life analysis."""

import json
from pathlib import Path
import numpy as np
from agent18 import GROUPS, RATE, rng
from trial18 import CHECK, FIELDS
from world18 import SEEDS, MODES, KINDS


def rows(folder, seed, mode):
    with np.load(folder / f"{mode}{seed}.npz", allow_pickle=False) as f:
        return [
            {k: f[f"{i}_{k}"] for k in ("metrics", "check", "early", "kinds")}
            for i in range(len(f.files) // 10)
        ]


def audit_row(z):
    late = z[:, CHECK.index("late")].astype(bool)
    a = {k: z[late, i] for i, k in enumerate(CHECK)}
    hit = a["gain"] >= 0.02
    paid = a["opened"].astype(bool)
    explored = a["initial"].astype(bool)
    gain = (a["gain"] - a["fee"]) * (a["opened"] - a["initial"])
    return [
        len(hit),
        hit.sum(),
        (hit & paid).sum(),
        (~hit & paid).sum(),
        (paid != explored).sum(),
        gain.mean() if len(hit) else 0.0,
    ]


def analyze(records, seed, names=GROUPS):
    idx = rng(seed, 315).integers(len(records), size=(5000, len(records)))

    def interval(x):
        lo, hi = np.quantile(x[idx].mean(1), [0.025, 0.975])
        return [float(x.mean()), float(lo), float(hi)]

    m = np.stack([r["metrics"] for r in records])
    d = {k: m[:, :, i] for i, k in enumerate(FIELDS)}
    e = np.stack([r["early"] for r in records])
    kinds = np.stack([r["kinds"] for r in records])
    tests = np.array([audit_row(r["check"]) for r in records])
    out = {}
    for p, name in enumerate(names):
        v = {k: float(u[:, p].mean()) for k, u in d.items()}
        for k in (
            "spent",
            "steps",
            "skips",
            "alarms",
            "detected",
            "eligible",
            "opened",
            "adopted",
            "repairs",
            "swaps",
            "updates",
        ):
            v[k] = int(d[k][:, p].sum())
        for k in ("peak", "max_width"):
            v[k] = int(d[k][:, p].max())
        v["fraction"] = v["spent"] / (RATE * v["steps"])
        v["life_gain"] = interval(d["life"][:, p] - d["life"][:, 0])
        if e.shape[-1] > 1:
            v["gain"] = interval(d["early"][:, p] - d["early"][:, 0])
            v["relative"] = v["gain"][0] / v["early"]
            v["kinds"] = {
                label: float(e[:, p, 22:][kinds[:, 22:] == j].mean())
                for j, label in enumerate(KINDS)
                if j
            }
        else:
            del v["early"]
        out[name] = v
    if e.shape[-1] > 1:
        n, pos, tp, fp, changed = map(int, tests[:, :5].sum(0))
        audit = out["audit"] = dict(
            n=n,
            positive=pos,
            detected=tp,
            unnecessary=fp,
            changed=changed,
            recall=tp / pos if pos else None,
            fpr=fp / (n - pos) if n > pos else None,
            different=changed / n if n else None,
            net_gain=interval(tests[:, 5]),
        )
        a = out[names[0]]
        saving = 1 - a["spent"] / out["full"]["spent"]
        out["saving"] = saving
        out["criteria"] = dict(
            diagnosis=bool(
                pos >= 10
                and n > pos
                and tp >= 0.6 * pos
                and fp <= 0.5 * (n - pos)
                and changed >= 0.05 * n
                and audit["net_gain"][1] > 0
                and np.all(tests[:, 0] > 0)
            ),
            quality=out["narrow"]["relative"] >= 0.03
            and all(out[k]["gain"][1] > 0 for k in ("narrow", "frozen", "shuffled"))
            and a["life"] <= 1.05 * out["narrow"]["life"],
            cost=a["early"] <= 1.05 * out["full"]["early"] and saving >= 0.10,
            heuristic=out["heuristic"]["gain"][1] > 0,
        )
    return out


def report(folder=Path("raw")):
    out = {str(s): {} for s in (*SEEDS, "pooled")}
    for mode in MODES:
        all_rows = []
        for seed in SEEDS:
            z = rows(folder, seed, mode)
            out[str(seed)][mode] = analyze(z, seed)
            all_rows.extend(z)
        out["pooled"][mode] = analyze(all_rows, 18)
    return json.dumps(out, indent=2, allow_nan=False) + "\n"


if __name__ == "__main__":
    with Path("summary.json").open("x") as f:
        f.write(report())
