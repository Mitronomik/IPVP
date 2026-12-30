"""Prespecified paired comparisons. Only the evaluator can use this file."""

from pathlib import Path
import json
import numpy as np
from trial23 import SEEDS, PATHS, LIMIT, rng, METHODS


def metrics(z, rows, t, layout):
    ids = layout[rows[..., :2]]
    key = z["obs"][t, 0].astype(int)
    key = key.reshape((-1,) + (1,) * (ids.ndim - 2))
    hit = ids[..., 0] == key
    other = ids[..., 1] == key
    pos = t.reshape(key.shape)
    clean = z["ledger"][pos, ids[..., 0], 1]
    assert np.isfinite(clean).all() and not (hit & other).any()
    return np.stack([hit, clean, other], axis=-1)


def per_life(z):
    c = z["cuts"]
    a = z["rows"]
    p = z["layouts"]
    out = {}
    for i, path in enumerate(PATHS):
        b = z[f"born{i}_0"]
        d = z[f"sealed{i}_0"]
        m = z[f"maps{i}_0"]
        out[path + "_size"] = len(m)
        out[path + "_sealed"] = int((d > 0).sum())
        out[path + "_alloc"] = float(len(m) > 1)
        whole = []
        for k, ch in enumerate(path):
            q = path + str(k)
            layout = p["ABCD".index(ch)]
            t = np.arange(c[k], c[k + 1])
            rows = a[i, t]
            v = metrics(z, rows, t, layout)
            whole.append(v)
            out[q] = v.mean(0)
            out[q + "early"] = v[:LIMIT].mean(0)
            out[q + "late"] = v[-LIMIT:].mean(0)
            born = (b >= c[k]) & (b < c[k + 1]) & (np.arange(len(b)) != 0)
            complete = born & (d > b) & (d <= c[k + 1])
            correct = (layout[m.argmax(2)] == np.arange(6)).sum(1)
            out[q + "new"] = float(born.any())
            out[q + "done"] = float(complete.any())
            out[q + "accurate"] = float((complete & (correct >= 5)).any())
            # No credit before sealing. One module must account for the quota.
            count = [
                int(
                    (
                        (rows[-LIMIT:, 0, 2] == j)
                        & (t[-LIMIT:] >= d[j])
                        & (v[-LIMIT:, 0, 0] > 0)
                    ).sum()
                )
                for j in np.flatnonzero(complete & (correct >= 5))
            ]
            out[q + "created"] = float(max(count, default=0) >= 12)
            if k in (2, 3) and ch in "AB":
                ok = (
                    [0]
                    if ch == "A"
                    else np.flatnonzero(
                        (b >= c[1]) & (b < c[2]) & (d > b) & (d <= c[2])
                    )
                )
                hit = np.isin(rows[:LIMIT, 0, 2], ok) * v[:LIMIT, 0, 0]
                out[q + "hits"] = int(hit.sum())
                out[q + "quota"] = float(hit.sum() >= 12)
        out[path + "_all"] = np.concatenate(whole).mean(0)
    out["frozen"] = metrics(z, z["frozen"], np.arange(c[3], c[3] + LIMIT), p[1]).mean(0)
    out["blocked"] = metrics(z, z["blocked"], np.arange(c[2], c[3]), p[2]).mean(0)
    return out


def stats(data, seed):
    idx = rng(seed, 232).integers(len(data), size=(5000, len(data)))
    m = {k: np.stack([v[k] for v in data]) for k in data[0]}
    out = {k: v.mean(0).tolist() for k, v in m.items()}

    def interval(x):
        return [float(x.mean()), *np.quantile(x[idx].mean(1), [0.025, 0.975]).tolist()]

    def error(full, comp):
        return dict(
            relative=float(1 - full.mean() / comp.mean()), gain=interval(comp - full)
        )

    f = m["frozen"][:, :, 0]
    out["probe"] = interval(f[:, 0] - f[:, 1])
    out["exclude"] = interval(f[:, 0] - f[:, 2])
    out["second"] = error(m["ABAB3early"][:, 0, 1], m["ABAB3early"][:, 1, 1])
    v = 0.5 * (m["ABAB2early"] + m["ABAB3early"])
    for j in range(1, len(METHODS)):
        out["choice_" + METHODS[j]] = error(v[:, 0, 1], v[:, j, 1])
    out["creation"] = error(m["ABCB2"][:, 0, 1], m["blocked"][:, 1])
    out["vs_continuous"] = error(m["ABCB2"][:, 0, 1], m["ABCB2"][:, -1, 1])
    out["retention"] = interval(m["ABCB3early"][:, 0, 0] - m["ABCB3early"][:, 3, 0])
    out["stable"] = interval(m["AAAA_all"][:, 0, 0] - m["AAAA_all"][:, 4, 0])

    def positive(key, goal):
        return out[key][0] >= goal and out[key][1] > 0

    def better(key, goal=0.05):
        return out[key]["relative"] >= goal and out[key]["gain"][1] > 0

    out["criteria"] = dict(
        probe=positive("probe", 0.05) and better("second"),
        choice=min(out["ABAB2quota"], out["ABAB3quota"]) >= 0.7
        and positive("exclude", 0.15)
        and better("choice_rule")
        and better("choice_simple13"),
        creation=out["ABCB2created"] >= 0.7
        and better("creation", 0.2)
        and out["vs_continuous"]["relative"] >= -0.1
        and max(out["ABBB2new"], out["AAAA_alloc"]) <= 0.2,
        retention=out["ABCB3quota"] >= 0.7
        and positive("retention", 0.10)
        and out["stable"][0] >= -0.02,
    )
    return out


def report(folder=Path("raw")):
    out = {}
    all_lives = []
    for s in SEEDS:
        data = []
        for i in range(10):
            with np.load(folder / f"life{s+i}.npz") as f:
                data.append(per_life(f))
        out[s] = stats(data, s)
        all_lives += data
    out["pooled"] = stats(all_lives, 23)
    return json.dumps(out, indent=2, allow_nan=False) + "\n"


if __name__ == "__main__":
    with open("summary.json", "x") as f:
        f.write(report())
