"""Registered scoring with paired life-level percentile intervals."""

from pathlib import Path
import json
import numpy as np
from agent27 import SEEDS, METHODS, PATHS, rng, THRESHOLD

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
    out["bad"] = (out["primary"] >= 0.08).astype(float)
    repeat, change = z["testresults"][:, :, 0, 1], z["testresults"][:, :, 1, 1]
    ok = z["teststeps"] >= 0
    delta = repeat - change
    harm = delta >= 0.005
    help_ = delta <= -0.005
    decisions = z["pred"] >= THRESHOLD
    out["coverage"] = ok.sum(0)
    out["classes"] = np.stack((harm.sum(0), help_.sum(0)))
    out["success"] = np.stack(
        (
            (decisions & harm[:, :, None]).sum(0),
            ((~decisions) & help_[:, :, None]).sum(0),
        )
    )
    loss = np.where(decisions, change[:, :, None], repeat[:, :, None])
    allcosts = np.concatenate((loss, repeat[:, :, None], change[:, :, None]), axis=2)
    out["local"] = allcosts[ok].mean(0) if ok.any() else np.zeros(5)
    return out


def ratio(num, den):
    return np.divide(num, den, out=np.full_like(num, 0.5, dtype=float), where=den != 0)


def stats(data, seed):
    idx = rng(seed, 274).integers(len(data), size=(5000, len(data)))
    m = {k: np.stack([v[k] for v in data]) for k in data[0]}
    out = {k: v.mean(0).tolist() for k, v in m.items()}
    for key in ("coverage", "classes", "success"):
        out[key] = m[key].sum(0).tolist()

    def interval(x):
        return [float(x.mean()), *np.quantile(x[idx].mean(1), [0.025, 0.975]).tolist()]

    def gain(x, y):
        return dict(
            relative=float(1 - x.mean() / y.mean()) if y.mean() else 0.0,
            delta=interval(y - x),
        )

    for j, k in enumerate(METHODS[1:], 1):
        out["vs_" + k] = gain(m["primary"][:, 0], m["primary"][:, j])
    for j, k in enumerate(("counts", "shuffle", "repeat", "change"), 1):
        out["local_" + k] = gain(m["local"][:, 0], m["local"][:, j])
    den = m["classes"].sum(0)
    num = m["success"].sum(0)
    family = ratio(num, den[:, :, None])
    ba = ratio(num.sum(1), den.sum(1)[:, None]).mean(0)
    boot = ratio(
        m["success"][idx].sum((1, 3)), m["classes"][idx].sum((1, 3))[:, :, None]
    ).mean(1)
    out["family"] = family.tolist()
    out["balanced"] = ba.tolist()
    for j, k in enumerate(("counts", "shuffle"), 1):
        out["BA_" + k] = [
            float(ba[0] - ba[j]),
            *np.quantile(boot[:, 0] - boot[:, j], [0.025, 0.975]).tolist(),
        ]
    out["median"] = np.median(m["primary"], 0).tolist()
    tail = np.sort(m["primary"], axis=0)[-len(data) // 5 :].mean(0)
    out["tail"] = tail.tolist()

    def wins(k, cut):
        return out[k]["relative"] >= cut and out[k]["delta"][1] > 0

    out["criteria"] = dict(
        distinguish=bool(
            den.min() >= 10
            and family[:, :, 0].min() >= 0.60
            and ba[0] >= 0.65
            and all(
                out[k][0] >= 0.05 and out[k][1] > 0 for k in ("BA_counts", "BA_shuffle")
            )
        ),
        utility=bool(
            m["coverage"].sum(1).min() > 0
            and wins("local_repeat", 0.05)
            and wins("local_change", 0.05)
            and wins("local_counts", 0.03)
        ),
        transfer=wins("vs_v17", 0.10)
        and wins("vs_guard", 0.05)
        and out["primary"][0] <= 1.1 * min(out["primary"][6:]),
        risk=bool(
            out["bad"][0] <= min(out["bad"][4], out["bad"][6])
            and tail[0] <= 0.9 * tail[3]
            and out["create"][0] >= 0.7
            and out["stable"][0] <= 0.2
        ),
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
    out["pooled"] = stats(items, 27)
    return json.dumps(out, indent=2, allow_nan=False) + "\n"


if __name__ == "__main__":
    with open("summary.json", "x") as f:
        f.write(report())
