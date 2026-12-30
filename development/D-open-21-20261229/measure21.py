"""Paired inference over independent streams and interval-level diagnostics."""

import json
from pathlib import Path
import numpy as np
from agent21 import rng
from world21 import KINDS, SEEDS
from run21 import GROUPS, MODES


def lives(folder, s, mode):
    with np.load(folder / f"{mode}{s}.npz", allow_pickle=False) as f:
        return [
            {k.split("_", 1)[1]: f[k] for k in f.files if k.startswith(f"{i}_")}
            for i in range(10)
        ]


def combine(rows, k):
    return np.concatenate([r[k] for r in rows])


def values(row):
    x = row["mse"]
    return np.take_along_axis(x, row["choices"], axis=1)


def masks(rows):
    x = combine(rows, "mse")
    a = combine(rows, "choices")[:, 4]
    y = x[np.arange(len(x)), a]
    score = combine(rows, "score")
    empty = combine(rows, "keys")[np.arange(len(x)), a, 0, 0] < 0
    opportunity = np.minimum(x[:, 0], x[:, 2]) - np.minimum(x[:, 1], x[:, 3]) >= 0.02
    alert = np.maximum(score[:, 1], score[:, 3]) - np.maximum(0.0, score[:, 2]) >= 0.02
    fixed = (np.minimum(x[:, 0], x[:, 2]) - y >= 0.02) & opportunity & alert
    harmful = np.min(x[:, 1:], axis=1) - x[:, 0] >= 0.02
    helpful = x[:, 0] - np.min(x[:, 1:], axis=1) >= 0.02
    return dict(
        opportunity=opportunity,
        alert=alert,
        correct_alert=alert & opportunity,
        fixed=fixed,
        harm=harmful,
        blocked=harmful & empty,
        help=helpful,
        retained=helpful & (~empty) & (x[:, 0] - y >= 0.02),
        missed=helpful & empty,
        empty=empty,
        residual_harm=x[:, 2] - x[:, 0] >= 0.02,
        avoid=(x[:, 2] - x[:, 0] >= 0.02) & (y <= x[:, 0] + 1e-12),
        worse=y - x[:, 0] >= 0.02,
    )


def ratio(num, den):
    return float(num / den) if den else None


def summarize(rows, idx):
    m = np.stack(
        [
            np.average(values(z), axis=0, weights=z["span"][:, 1] - z["span"][:, 0])
            for z in rows
        ]
    )
    out = {}
    for j, k in enumerate(GROUPS):
        gain = m[:, j] - m[:, 4]
        out[k] = dict(
            mse=float(m[:, j].mean()),
            relative=ratio(gain.mean(), m[:, j].mean()),
            gain=[
                float(gain.mean()),
                *np.quantile(gain[idx].mean(1), [0.025, 0.975]).tolist(),
            ],
        )
    c = {k: int(v.sum()) for k, v in masks(rows).items()}
    rates = {
        k: ratio(c[a], c[b])
        for k, a, b in (
            ("fix", "fixed", "opportunity"),
            ("precision", "correct_alert", "alert"),
            ("block", "blocked", "harm"),
            ("keep", "retained", "help"),
            ("false_stop", "missed", "help"),
            ("avoid", "avoid", "residual_harm"),
        )
    }
    spans = combine(rows, "span")
    loss = np.concatenate([values(r) for r in rows])
    empty = masks(rows)["empty"]
    bins = {}
    for j, name in enumerate(KINDS):
        ok = (spans[:, 3] == j) & (spans[:, 5] == 0)
        bins[name] = dict(
            n=int(ok.sum()),
            empty=float(empty[ok].mean()),
            mse=loss[ok].mean(0).tolist(),
        )
    # First three decisions wholly inside a new single/pair section following noise or linear.
    returns = []
    for r in rows:
        t = r["span"]
        for j in range(1, len(r["cuts"]) - 1):
            ids = np.flatnonzero((t[:, 2] == j) & (t[:, 5] == 0))
            prev = np.flatnonzero(t[:, 2] == j - 1)
            if len(ids) and len(prev) and t[ids[0], 3] <= 1 and t[prev[-1], 3] >= 3:
                v = values(r)[ids[:3]]
                returns.append(bool(np.any(v[:, 0] - v[:, 4] >= 0.02)))
    return dict(
        groups=out,
        counts=c,
        rates=rates,
        kinds=bins,
        returns=[sum(returns), len(returns)],
        decisions=len(spans),
        steps=int((spans[:, 1] - spans[:, 0]).sum()),
        action_counts=np.bincount(combine(rows, "choices")[:, 4], minlength=4).tolist(),
        mean_search_cost=float(combine(rows, "cost").mean()),
    )


def stats(all_rows, s):
    idx = rng(s, 607).integers(
        len(all_rows["fault"]), size=(5000, len(all_rows["fault"]))
    )
    out = {mode: summarize(rows, idx) for mode, rows in all_rows.items()}
    f = out["fault"]
    c, r, g = f["counts"], f["rates"], f["groups"]
    damaged = (
        combine(all_rows["fault"], "mse")[:, 2]
        - combine(all_rows["clean"], "mse")[:, 2]
        >= 0.02
    )
    x = np.concatenate([values(v) for v in all_rows["fault"]])[damaged]
    delta = ratio((x[:, 2] - x[:, 4]).sum(), x[:, 2].sum())
    out["damage"] = dict(n=len(x), relative=delta)

    def passed(k):
        return g[k]["relative"] >= 0.05 and g[k]["gain"][1] > 0

    out["criteria"] = dict(
        repair=(r["fix"] >= 0.5 and r["precision"] >= 0.5 and delta >= 0.25)
        if c["opportunity"] >= 30 and c["alert"] >= 10 and len(x) >= 30
        else None,
        harm=(r["block"] >= 0.7 and r["keep"] >= 0.75)
        if c["harm"] >= 20 and c["help"] >= 100
        else None,
        improve=passed("residual")
        and passed("shuffled")
        and out["clean"]["groups"]["residual"]["relative"] >= -0.05,
        beat_audit=passed("audit"),
    )
    return out


def report(folder=Path("raw")):
    out = {}
    all_rows = {k: [] for k in MODES}
    for s in SEEDS:
        z = {k: lives(folder, s, k) for k in MODES}
        out[s] = stats(z, s)
        for k, r in z.items():
            all_rows[k].extend(r)
    out["pooled"] = stats(all_rows, 21)
    return json.dumps(out, indent=2, allow_nan=False) + "\n"


if __name__ == "__main__":
    text = report()
    with Path("summary.json").open("x") as f:
        f.write(text)
