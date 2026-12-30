"""Registered scoring with paired life-level percentile intervals."""

from pathlib import Path
import json
import numpy as np
from trial25 import SEEDS, METHODS, PATHS, rng
from agent25 import known


def performance(z, r, rows, t):
    addr = rows[..., 0].astype(int)
    program = z["layouts"][z["worlds"][r, t, None], addr]
    clean = z["ledger"][t[:, None], program, 1]
    assert np.isfinite(clean).all()
    return np.stack((program == z["obs"][t, None, 1], clean), axis=-1)


def per(z):
    c = z["cuts"]
    n = int(c[-1])
    out = {}
    rows = z["rows"]
    start, end = c[4:6]
    length = end - start
    for r, name in enumerate(PATHS):
        v = performance(z, r, rows[r], np.arange(n))
        out[name + "_X"] = v[start:end].mean(0)
        out[name + "_life"] = v.mean(0)
        out[name + "_back"] = v[end : end + 24].mean(0)
        out[name + "_late"] = v[end - 24 : end].mean(0)
        out[name + "_size"] = np.array(
            [len(z[f"end{r}_{k}maps"]) for k in range(len(METHODS))]
        )
        if r == 0:
            ret = v[end : end + 24, :, 0]
            late = v[end - 24 : end, :, 0]
        grow = rows[r, :, :, 3] == 4
        grow[:, -1] = rows[r, :, -1, 3] >= 2
        out[name + "_allocated"] = grow[start:end].any(0).astype(float)
        if name == "C":
            out["latency"] = np.where(
                grow[start:end].any(0), grow[start:end].argmax(0) + 1, length + 1
            )
        if name == "T":
            out["early"] = grow[start : start + int(z["L"]) + 1].any(0).astype(float)
    out["stable"] = (out["A_size"] > 1).astype(float)
    out["primary"] = np.mean(
        [out[p + "_X"][:, 1] for p in PATHS[:5]] + [out["C_back"][:, 1]], axis=0
    )
    out["whole"] = np.mean([out[p + "_life"][:, 1] for p in PATHS], axis=0)
    out["actions"] = np.stack(
        [(rows[:, :, :-1, 3] == a).sum((0, 1)) for a in range(5)], axis=1
    )
    out["samples"] = z["samples"]
    for key in ("reuse", "repair", "eligible", "create", "prior", "prior_hits"):
        out[key] = np.zeros(len(METHODS))

    def correct(m, layout):
        return known(m) & (z["layouts"][layout, m.argmax(1)] == np.arange(6))

    for k in range(len(METHODS)):
        j = rows[0, start - 1, k, 2]
        out["prior"][k] = j
        old = z[f"pre{k}maps"][j]
        right = correct(old, 2) & (np.arange(6) != z["h"])
        out["eligible"][k] = z[f"fault{k}"] >= 0
        out["repair"][k] = (
            out["eligible"][k] and correct(z[f"F{k}maps"][j], 2)[right].all()
        )
        hits = ((rows[0, end : end + 24, k, 2] == j) * ret[:, k]).sum()
        out["prior_hits"][k] = hits
        out["reuse"][k] = j != 0 and hits >= 12
        for i, m in enumerate(z[f"C{k}maps"]):
            if (
                z[f"C{k}born"][i] >= start
                and correct(m, 3).sum() >= 5
                and ((rows[0, end - 24 : end, k, 2] == i) * late[:, k]).sum() >= 12
            ):
                out["create"][k] = 1
    for key, r in (("delayC", 0), ("delayT", 1), ("blockF", 4), ("blockR", 0)):
        t = np.arange(end, end + 24) if key == "blockR" else np.arange(start, end)
        out[key] = performance(z, r, z[key][:, None], t).mean(0)[0]
    return out


def stats(data, seed):
    idx = rng(seed, 255).integers(len(data), size=(5000, len(data)))
    m = {k: np.stack([v[k] for v in data]) for k in data[0]}
    out = {k: v.mean(0).tolist() for k, v in m.items()}

    def interval(x):
        return [float(x.mean()), *np.quantile(x[idx].mean(1), [0.025, 0.975]).tolist()]

    def gain(x, y):
        return dict(relative=float(1 - x.mean() / y.mean()), delta=interval(y - x))

    for j, k in enumerate(METHODS[1:], 1):
        out["vs_" + k] = gain(m["primary"][:, 0], m["primary"][:, j])
    out["T_gain"] = gain(m["T_X"][:, 0, 1], m["T_X"][:, 1, 1])
    out["early_gain"] = interval(m["early"][:, 1] - m["early"][:, 0])
    for key, base in (
        ("delayC", "C_X"),
        ("delayT", "T_X"),
        ("blockF", "F_X"),
        ("blockR", "C_back"),
    ):
        out[key + "_effect"] = interval(m[key][:, 1] - m[base][:, 0, 1])

    def better(k, threshold):
        return out[k]["relative"] >= threshold and out[k]["delta"][1] > 0

    out["criteria"] = dict(
        horizon=all(
            better("vs_" + k, 0.10 if k in ("short", "shuffle") else 0.05)
            for k in ("short", "shuffle", "wait", "rush", "v15")
        ),
        selective=out["early"][0] <= 0.2
        and out["B_allocated"][0] <= 0.2
        and out["stable"][0] <= 0.1
        and out["create"][0] >= 0.7
        and out["C_X"][0][1] <= 1.1 * out["C_X"][-1][1],
        retain=out["reuse"][0] >= 0.7
        and out["repair"][0] >= 0.7
        and out["D_X"][0][1] <= 1.1 * out["D_X"][3][1],
        early=out["early_gain"][0] >= 0.2
        and out["early_gain"][1] > 0
        and better("T_gain", 0.1)
        and better("vs_limited", 0.05),
    )
    return out


def report(folder=Path("raw")):
    out = {}
    items = []
    for seed in SEEDS:
        data = []
        for i in range(10):
            with np.load(folder / f"life{seed+i}.npz") as f:
                data.append(per(dict(f)))
        out[seed] = stats(data, seed)
        items.extend(data)
    out["pooled"] = stats(items, 25)
    return json.dumps(out, indent=2, allow_nan=False) + "\n"


if __name__ == "__main__":
    with open("summary.json", "x") as f:
        f.write(report())
