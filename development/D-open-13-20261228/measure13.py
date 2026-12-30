"""Preregistered paired comparisons and descriptive breakdowns."""

import json
from pathlib import Path
import numpy as np
from agent13 import rng, OPS, PRICE, POLICIES
from lab13 import SEEDS, RULES, PAIRS, MODES


def ci(d, idx):
    x = d.reshape(len(d), -1).mean(1)
    return [float(x.mean()), *np.quantile(x[idx].mean(1), [0.025, 0.975]).tolist()]


def rate(event, group):
    n = int(group.sum())
    a = int((event & group).sum())
    return [a, n, a / n if n else None]


def stats_a(z, seed):
    out = {}
    for name, mask in [("negative", z["gap"] > 0), ("other", z["gap"] <= 0)]:
        pick = z["choices"][mask].astype(bool)
        err = z["err"][mask]
        gain = err[..., 0] - err[..., 1] - PRICE
        score = err[..., 0, None] - pick * gain[..., None]
        idx = rng(seed, 141).integers(len(pick), size=(5000, len(pick)))
        table = {}
        for label, s in [("primary", slice(4))] + [
            (p, slice(i, i + 1)) for i, p in enumerate(PAIRS)
        ]:
            a = pick[:, s]
            g = gain[:, s]
            j = score[:, s]
            policies = {}
            for i, k in enumerate(RULES):
                policies[k] = dict(
                    J=float(j[..., i].mean()),
                    refused=float(1 - a[..., i].mean()),
                    reject=rate(~a[..., i], g <= -0.01),
                    allow=rate(a[..., i], g >= 0.01),
                    gain=ci(j[..., i] - j[..., 0], idx),
                )
            table[label] = policies
        delta = pick[:, :2, 6].astype(float) - pick[:, :2, 0]
        out[name] = dict(
            sources=int(mask.sum()), swap_effect=ci(delta, idx), table=table
        )
    if seed in SEEDS:
        p = out["negative"]
        main = p["table"]["primary"]
        out["checks"] = dict(
            accuracy=all(
                main["learned"][key][1] >= 30 and main["learned"][key][2] >= 0.7
                for key in ("reject", "allow")
            ),
            beats_fixed=all(main[k]["gain"][0] > 0 for k in ("ban", "repeat")),
            memory=all(main[k]["gain"][1] > 0 for k in ("blind", "shuffled")),
            swap=p["swap_effect"][0] >= 0.1,
        )
        out["support"] = all(out["checks"].values())
    return out


def stats_b(z, seed):
    idx = rng(seed, 142).integers(len(z["rows"]), size=(5000, len(z["rows"])))
    out = {}
    for label, s in [("primary", slice(4))] + [
        (p, slice(i, i + 1)) for i, p in enumerate(MODES)
    ]:
        rows = z["rows"][:, s]
        x = rows[:, :, 0]
        action = x[..., 0].astype(int)
        ablated = z["off"][:, s, 0]
        off = np.full(action.shape, np.nan)
        for t in (0, 1):
            count = (action[:, :, : t + 1] > 0).sum(-1)
            off[:, :, t] = np.where(
                action[:, :, t] > 0,
                np.take_along_axis(ablated, (count - 1)[..., None], axis=-1)[..., 0],
                np.nan,
            )
        ops = {}
        for i, k in enumerate(OPS):
            mask = action == i
            ops[k] = dict(
                useful=rate(x[..., 2] <= 0.98 * x[..., 3], mask),
                disable_hurts=rate(off >= 1.02 * x[:, :, -1, 2, None], mask)
                if i
                else None,
            )
        policies = {}
        for i, k in enumerate(POLICIES):
            end = rows[:, :, i, -1]
            policies[k] = dict(
                mse=float(end[..., 2].mean()),
                J=float(end[..., 4].mean()),
                shape=end[..., 5:10].mean((0, 1)).tolist(),
                probes=float(end[..., 10].mean()),
                gain=ci(end[..., 4] - x[:, :, -1, 4], idx),
            )
        out[label] = dict(
            ops=ops,
            policies=policies,
            both=int(((action == 2).any(-1) & (action == 3).any(-1)).sum()),
            double_layer=int((action == 2).all(-1).sum()),
            veto=int(x[..., 1].sum()),
            episodes=int(action.size // 2),
        )
    if seed in SEEDS:
        p = out["primary"]

        def beats(k):
            return p["policies"][k]["gain"][1] > 0

        out["checks"] = dict(
            useful=all(
                p["ops"][k]["useful"][1] >= 20 and p["ops"][k]["useful"][2] >= 0.6
                for k in ("layer", "module")
            ),
            beats_small_width=beats("small") and beats("width_only"),
            layer=beats("no_layer"),
            module=beats("no_module"),
            memory=beats("no_memory") and beats("ban"),
        )
        out["structural_support"] = (
            out["checks"]["useful"] and out["checks"]["beats_small_width"]
        )
    return out


def report():
    result = {}
    for name, fn in [("trial", stats_a), ("life", stats_b)]:
        parts = []
        reports = {}
        for seed in SEEDS:
            with np.load(f"raw/{name}{seed}.npz") as f:
                part = {k: f[k] for k in f.files}
            parts.append(part)
            reports[seed] = fn(part, seed)
        pooled = {k: np.concatenate([z[k] for z in parts]) for k in parts[0]}
        reports["pooled"] = fn(pooled, 13)
        result[name] = reports
    return json.dumps(result, indent=2, allow_nan=False) + "\n"


if __name__ == "__main__":
    Path("summary.json").write_text(report())
