"""Prespecified comparisons; key, clean loss and phase are evaluator-only."""

from pathlib import Path
import numpy as np
import json
from trial24 import SEEDS, METHODS, PATHS, rng, known


def perf(z, rows, t, w):
    address = rows[..., 0].astype(int)
    step = t[:, None]
    rec = z["layouts"][w[:, None], address]
    clean = z["ledger"][step, rec, 1]
    assert np.isfinite(clean).all()
    return np.stack((rec == z["obs"][step, 1], clean), axis=-1)


def per(z):
    c = z["cuts"]
    h = int(z["h"])
    j = int(z["priorid"])
    b = z["layouts"][2]

    def correct(m, layout=b):
        return known(m) & (layout[m.argmax(1)] == np.arange(6))

    old = z["priormaps"][j]
    good = correct(old) & (np.arange(6) != h)
    incomplete = j != 0 and good.sum() >= 4 and not known(old)[h]
    now = correct(z["x1maps"][j])
    out = dict(
        partial=float(incomplete),
        fill=float(incomplete and now[h] and now[good].all()),
        prior_links=int(good.sum()),
        prior_known=int(known(old).sum()),
    )
    for r, path in enumerate(PATHS):
        t = np.arange(c[4], c[5])
        back = np.arange(c[5], c[5] + 24)
        rows = z["rows"][r]
        w = z["worlds"][r]
        x = perf(z, rows[t], t, w[t])
        y = perf(z, rows[back], back, w[back])
        out[path + "X"] = x.mean(0)
        out[path + "late"] = x[-24:].mean(0)
        out[path + "back"] = y.mean(0)
        out[path + "size"] = np.array(
            [len(z[f"end{r}_{k}maps"]) for k in range(len(METHODS))]
        )
        events = rows[t, 0, 3]
        out[path + "split"] = int((events == 3).any())
        out[path + "grow"] = int((events >= 2).any())
        if path == "C":
            out["reuse"] = float(
                j != 0 and ((rows[back, 0, 2] == j) * y[:, 0, 0]).sum() >= 12
            )
            out["keep"] = float((correct(z["x0maps"][j]) & good).sum() >= 4)
            valid = [
                k
                for k, m in enumerate(z["x0maps"])
                if z["x0born"][k] >= c[4]
                and correct(m, z["layouts"][3]).sum() >= 5
                and ((rows[t[-24:], 0, 2] == k) * x[-24:, 0, 0]).sum() >= 12
            ]
            out["grow"] = float(incomplete and out["keep"] and bool(valid))
            out["override"] = float(
                incomplete and ((events == 3) & (rows[t - 1, 0, 2] == j)).any()
            )
            out["score"] = (x[:, :, 1].mean(0) + y[:, :, 1].mean(0)) / 2
    out["stable"] = float(len(z["end4_0maps"]) > 1)
    f = perf(z, z["frozen"], back, np.full(24, 2))
    out["frozen"] = f.mean(0)
    k = int(z["damage"])
    out["eligible"] = int(k >= 0)
    out["repair"] = np.array(
        [
            float(k >= 0 and correct(z[f"damaged{i}maps"][j])[good].all())
            for i in range(2)
        ]
    )
    out["fault_perf"] = perf(z, z["fault"], t, np.full(len(t), 2)).mean(0)
    return out


def stats(data, s):
    idx = rng(s, 242).integers(len(data), size=(5000, len(data)))
    m = {k: np.stack([v[k] for v in data]) for k in data[0]}
    out = {k: v.mean(0).tolist() for k, v in m.items()}

    def interval(x):
        return [float(x.mean()), *np.quantile(x[idx].mean(1), [0.025, 0.975]).tolist()]

    def advantage(a, b):
        return dict(relative=float(1 - a.mean() / b.mean()), gain=interval(b - a))

    for k, name in enumerate(METHODS[1:], 1):
        out["vs_" + name] = advantage(m["score"][:, 0], m["score"][:, k])
    out["archive_gain"] = interval(m["frozen"][:, 0, 0] - m["frozen"][:, 1, 0])
    out["repair_gain"] = interval(m["repair"][:, 0] - m["repair"][:, 1])
    out["D_ratio"] = float(m["DX"][:, 0, 1].mean() / m["DX"][:, 3, 1].mean())

    def gain(k, x):
        return out[k][0] >= x and out[k][1] > 0

    def better(k, x):
        return out["vs_" + k]["relative"] >= x and out["vs_" + k]["gain"][1] > 0

    out["criteria"] = dict(
        preserve=min(out[k] for k in ("partial", "fill", "grow")) >= 0.7,
        reuse=out["reuse"] >= 0.7 and gain("archive_gain", 0.15),
        repair=out["repair"][0] >= 0.7
        and gain("repair_gain", 0.3)
        and out["D_ratio"] <= 1.1,
        revise=out["override"] >= 0.7
        and max(out["Bsplit"], out["Tsplit"]) <= 0.2
        and out["stable"] <= 0.1
        and all(
            better(k, 0.1 if k in ("strict", "off") else 0.05) for k in METHODS[1:-1]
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
    out["pooled"] = stats(items, 24)
    return json.dumps(out, indent=2, allow_nan=False) + "\n"


if __name__ == "__main__":
    with open("summary.json", "x") as f:
        f.write(report())
