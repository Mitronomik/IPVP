"""Registered scoring with paired life-level percentile intervals."""

from pathlib import Path
import json
import numpy as np
from agent26 import SEEDS, METHODS, PATHS, rng
from itertools import combinations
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
        [(rows[:, :, :, 3] == a).sum((0, 1)) for a in range(5)], axis=1
    )
    out["samples"] = np.array([z["warm_n"], z["n0"], z["n1"], z["v16_n"]])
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
    losses = counterfactual(z)
    scored = []
    ranks = []
    changes = []
    for case, loss in enumerate(losses):
        valid = np.flatnonzero(np.isfinite(loss))
        if not len(valid):
            continue
        picked = z["choice"][case]
        assert set(picked) <= set(valid)
        scored.append(np.r_[loss[picked], loss[valid].mean(), loss[valid].min()])
        delta = loss[picked[4]] - loss[picked[0]]
        changes.append([picked[0] != picked[4], delta >= 0.005, delta <= -0.005])
        pred = z["estimates"][case]
        for a, b in combinations(valid, 2):
            if abs(loss[a] - loss[b]) >= 0.005:
                ranks.append(
                    0.5 + 0.5 * np.sign((pred[:, a] - pred[:, b]) * (loss[a] - loss[b]))
                )
    out["npoints"] = len(scored)
    out["npairs"] = len(ranks)
    out["local"] = np.mean(scored, 0) if scored else np.zeros(8)
    out["order"] = np.mean(ranks, 0) if ranks else np.full(5, 0.5)
    out["changes"] = np.mean(changes, 0) if changes else np.zeros(3)
    out["bad"] = (out["primary"] >= 0.08).astype(float)
    return out


def counterfactual(z):
    loss = np.full((6, 5), np.nan)
    for case, t in enumerate(z["times"]):
        if t < 0:
            continue
        valid = np.flatnonzero(z["alt"][case, :, 0, 0] >= 0)
        a = z["alt"][case, valid].transpose(1, 0, 2)
        loss[case, valid] = performance(z, case % 5, a, np.arange(t, t + 48))[
            :, :, 1
        ].mean(0)
    return loss


def stats(data, seed):
    idx = rng(seed, 263).integers(len(data), size=(5000, len(data)))
    m = {k: np.stack([v[k] for v in data]) for k in data[0]}
    out = {k: v.mean(0).tolist() for k, v in m.items()}

    def interval(x):
        return [float(x.mean()), *np.quantile(x[idx].mean(1), [0.025, 0.975]).tolist()]

    def gain(x, y):
        return dict(
            relative=float(1 - x.mean() / y.mean()) if y.mean() else 0.0,
            delta=interval(y - x),
        )

    for j, k in enumerate(METHODS[1:], 1):
        out["vs_" + k] = gain(m["primary"][:, 0], m["primary"][:, j])
    for j, k in enumerate((*METHODS[1:], "uniform"), 1):
        out["local_" + k] = gain(m["local"][:, 0], m["local"][:, j])
    out["order_gain"] = interval(m["order"][:, 0] - m["order"][:, 2])
    out["revision"] = interval(m["changes"][:, 1] - m["changes"][:, 2])
    out["median"] = np.median(m["primary"], 0).tolist()
    out["tail"] = np.sort(m["primary"], axis=0)[-len(data) // 5 :].mean(0).tolist()

    def wins(k, cut):
        return out[k]["relative"] >= cut and out[k]["delta"][1] > 0

    out["criteria"] = dict(
        causal=wins("local_uniform", 0.05)
        and wins("local_random", 0.05)
        and out["order"][0] >= 0.60
        and out["order_gain"][0] >= 0.05
        and out["order_gain"][1] > 0,
        revise=out["revision"][0] >= 0.10 and out["revision"][1] > 0,
        transfer=all(
            wins("vs_" + k, 0.05 if k == "wait" else 0.1)
            for k in ("random", "sign", "v16", "wait")
        ),
        risk=out["bad"][0] <= min(out["bad"][3], out["bad"][5])
        and out["tail"][0] <= min(0.9 * out["tail"][3], out["tail"][5])
        and out["early"][0] <= out["early"][3]
        and out["create"][0] >= 0.7,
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
    out["pooled"] = stats(items, 26)
    return json.dumps(out, indent=2, allow_nan=False) + "\n"


if __name__ == "__main__":
    with open("summary.json", "x") as f:
        f.write(report())
