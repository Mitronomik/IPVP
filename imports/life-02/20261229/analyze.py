"""Recompute exams from archived tensors and score L02. No training."""

import csv
import json
from pathlib import Path
import sys
import zipfile
import life02 as L
from life02 import np


def unpack(flat, widths):
    pos = 0
    for group in widths:
        models = []
        for n in group:
            n = int(n)
            assert n in (3, 6, 9, 12)
            arr = []
            for shape in ((n, 4), (n, n), (2, n), (n,), (2,)):
                size = int(np.prod(shape))
                arr.append(flat[pos : pos + size].reshape(shape))
                pos += size
            models.append(L.d0.RNN(*arr))
        yield models
    assert pos == len(flat)


def audit(path, seed, line):
    with zipfile.ZipFile(path) as file:
        assert sorted(file.namelist()) == ["journal.npy", "weights.npy", "widths.npy"]
    doc, w, a = L.read(path)
    assert (doc["line"], doc["seed"]) == (line, seed)
    assert tuple(doc["modes"]) == L.MODES
    assert w.shape == (101, 8) and a.dtype == np.float64 and np.isfinite(a).all()
    assert len(doc["events"]) == 100
    assert not any(x in str(doc) for x in ("/Users/", "ghp_", "github_pat_", "Bearer "))
    flags = {k: [] for k in L.VARIANTS}
    for g, models in enumerate(unpack(a, w)):
        if g == 0:
            for j in (1, 3, 4, 5, 6, 7):
                for left, right in zip(models[0].arrays(), models[j].arrays()):
                    np.testing.assert_array_equal(left, right)
            continue
        ev = doc["events"][g - 1]
        assert ev["g"] == g and max(ev["mac"]) <= L.CAP and min(ev["mac"]) > 0
        assert ev["history"] == (
            [1, g - 3, g - 2, g - 1] if g > 5 else list(range(1, g))
        )
        for name, d in ev["events"].items():
            j = L.MODES.index(name)
            assert d["parent_n"] == w[g - 1, j]
            grow = d["operation"] == "grow"
            assert d["candidate_n"] == d["parent_n"] + 3 * int(grow)
            assert d["candidate_n"] <= 12
            assert w[g, j] == (d["candidate_n"] if d["accepted"] else d["parent_n"])
            if name == "v01":
                continue
            gate = name == "open" or (
                g > 12 if name == "delay" else g >= 4 and sum(flags[name][-3:]) >= 2
            )
            assert gate == d["gate"] and (gate or not grow)
            b, c = d["first"]
            flags[name].append(b > 0.01 and b > 0.9 * d["before"])
            fresh = d["fresh"]
            assert (fresh is not None) == (c < b and c <= (0.95 if grow else 0.99) * b)
            allow = fresh is not None and fresh[1] < fresh[0]
            old = d["archive"]
            if fresh is not None:
                assert len(old) == len(ev["history"])
            if old:
                v = np.array(old)
                if name == "pooled":
                    v = v.sum(axis=0, keepdims=True)
                allow = allow and bool(np.all(v[:, 1] <= 1.05 * v[:, 0]))
            assert allow == d["accepted"]
        for law in (0, 1):
            panel = L.life.exam(seed, line, g, law)
            np.testing.assert_allclose(
                [m.loss(panel) for m in models],
                np.array(ev["mse"])[:, law],
                atol=1e-12,
                rtol=0,
            )
    transfer = L.novel(seed, line)
    np.testing.assert_allclose(
        [m.loss(transfer) for m in models], doc["transfer"], rtol=0, atol=1e-12
    )
    return doc, w


def score(doc, w):
    ev = doc["events"]
    errors = np.array([e["mse"] for e in ev])
    spent = np.cumsum([e["mac"] for e in ev], axis=0)
    endpoint = (spent <= spent[-1].min()).sum(axis=0)
    out = []
    for j, key in enumerate(L.MODES):
        end = endpoint[j]
        changes = np.flatnonzero(np.diff(w[:, j].astype(int)) > 0) + 1
        out.append(
            dict(
                seed=doc["seed"],
                line=doc["line"],
                method=key,
                E=errors[:, j].mean(),
                F=errors[[23, 47, 71, 95], j, 0].mean(),
                T=doc["transfer"][j],
                MAC=int(spent[-1, j]),
                early=int(w[12, j] == 12),
                late=int(any(changes > 12)),
                final_n=int(w[-1, j]),
                matched_g=int(end),
                matched_E=errors[end - 1, j].mean(),
                never=int(not len(changes)),
                growths=len(changes),
            )
        )
    return out


def summarize(rows, seed):
    modes = {
        k: [r for r in rows if r["method"] == k and seed in (None, r["seed"])]
        for k in L.MODES
    }
    vals = {
        k: {
            m: np.array([r[m] for r in seq])
            for m in seq[0]
            if m not in ("line", "method", "seed")
        }
        for k, seq in modes.items()
    }
    stats = {
        k: {m: float(v.mean()) for m, v in metrics.items()}
        for k, metrics in vals.items()
    }
    if seed is None:
        return dict(means=stats)
    idx = np.random.default_rng([seed, 90]).integers(0, 16, (10000, 16))
    diff = {}
    for k in vals:
        diff[k] = {}
        for m in ("E", "F", "T"):
            d = vals[k][m] - vals["v02"][m]
            lo, hi = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
            diff[k][m] = dict(
                mean=float(d.mean()),
                low=float(lo),
                high=float(hi),
                wins=int((d > 0).sum()),
            )
    s = stats["v02"]
    checks = dict(
        growth=[
            s["early"] <= 0.25,
            s["late"] >= 0.5,
            diff["open"]["E"]["low"] > 0,
            s["E"] <= 1.05 * stats["delay"]["E"],
        ],
        benefit=[
            s["E"] <= 0.97 * stats["v01"]["E"],
            diff["v01"]["E"]["low"] > 0,
            diff["rule"]["E"]["low"] > 0,
            s["E"] <= 1.02 * stats["fixed12"]["E"],
            s["MAC"] <= stats["fixed12"]["MAC"],
        ],
        retention=[diff["pooled"]["F"]["low"] > 0, s["F"] <= 1.05 * stats["v01"]["F"]],
        transfer=[s["T"] <= 1.05 * stats[k]["T"] for k in ("v01", "fixed12")],
    )
    return dict(
        means=stats,
        contrasts=diff,
        criteria=checks,
        passed={k: all(v) for k, v in checks.items()},
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    raw = Path(sys.argv[1])
    out = Path(sys.argv[2])
    rows = []
    for seed, line in L.RUNS:
        path = raw / f"{seed}-{line:02}.npz"
        rows.extend(score(*audit(path, seed, line)))
    assert len(rows) == 384
    out.mkdir(exist_ok=False)
    with (out / "lines.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    summary = {str(k): summarize(rows, k) for k in L.SEEDS}
    summary["all"] = summarize(rows, None)
    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    print(
        "48 lines, 4800 generations, 76800 exam losses and 384 transfer losses verified."
    )
