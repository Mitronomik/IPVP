"""Descriptive H26 tables generated from complete traces and frozen comparisons."""
from pathlib import Path
import csv
import gzip
import io
import json
import sys
import numpy as np


WORLDS = "stable memory sensor physical MS SM".split()
PAIRS = ((1, 2), (1, 3), (2, 3), (1, 4), (2, 5))
CHECK = ("repeat", "archive", "current")
MODES = "full threshold repeat current archive alternate nohistory forced hold seed1 seed2 seed3 closed h25".split()


def save(path, rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    data = stream.getvalue().encode("utf-8")
    if path.suffix == ".gz":
        data = gzip.compress(data, mtime=0)
    path.write_bytes(data)
    print(path.name, len(rows), "rows")


def contrasts(panel, summary, z, data):
    keys = []
    for family in ("tests", "checks"):
        for key, row in summary[family].items():
            data["tests.csv"].append(dict(panel=panel, family=family, metric=key,
                mean=row["mean"], low=row["low"], high=row["high"], p=row["p"],
                holm=row["holm"], passed=row["passed"], positive=row["positive"],
                negative=row["negative"], **{"series"+str(j+1): x for j, x in enumerate(row["series"])}))
            keys.append(key)
    for i, (seed, line) in enumerate(z["seeds"]):
        data["lines.csv"].append(dict(panel=panel, seed=seed, line=line, **{k: z[k][i] for k in keys}))


def pairs(panel, s, d, data):
    q = d["check"][..., 0]
    v = d["verdict"][..., 0]
    obtained = np.take_along_axis(d["answer"], q[..., None], axis=-1)[..., 0]
    for i, j in PAIRS:
        left, right = slice(i*2, 2*i+2), slice(j*2, 2*j+2)
        for t in (range(s, 5) if j <= 3 else [6, 7]):
            fi, fj = i, j if j <= 3 else 3-i
            m = d["cue"][:, left, t]
            x = d["sensor"][:, left, t]
            assert np.array_equal(m, d["cue"][:, right, t])
            assert np.array_equal(x, d["sensor"][:, right, t])
            equal_q = q[:, left, t] == q[:, right, t]
            equal_y = obtained[:, left, t] == obtained[:, right, t]
            equal = equal_q & equal_y
            paired = (v[:, left, t] == fi) & (v[:, right, t] == fj)
            margins = {}
            for head in ("pre", "post"):
                diff = d[head][:, left, t]-d[head][:, right, t]
                margins[head] = (diff[..., fi]-diff[..., fj])/2
            for group, mask in (("all", np.ones_like(x, bool)), ("conflict", m != x), ("agree", m == x)):
                if mask.any():
                    data["pairs.csv"].append(dict(panel=panel, first=WORLDS[i], second=WORLDS[j],
                        t=t, group=group, count=mask.sum(), same_probe=equal_q[mask].sum(),
                        same_probe_and_reply=equal[mask].sum(), both_correct=paired[mask].sum(),
                        pre=margins["pre"][mask].mean(), post=margins["post"][mask].mean(),
                        **{name: ((q[:, left, t] == probe) & mask).sum()
                           for probe, name in enumerate(CHECK)}))


def decisions(panel, d, data):
    target = np.where(d["cause"] == 0, d["target"]+1, d["cause"]+6)
    for w in range(12):
        for t in range(8):
            fault = d["fault"][:, w, t]
            for k, mode in enumerate(MODES):
                v = d["verdict"][:, w, t, k]
                data["decisions.csv"].append(dict(panel=panel, world=WORLDS[w//2], orientation="AB"[w % 2],
                    t=t, policy=mode, n=len(v), truth=fault[0],
                    accuracy=(v == fault).mean() if mode != "hold" else "",
                    exact=(d["action"][:, w, t, k] == target[:, w, t]).mean(),
                    J=d["J"][:, w, t, k].mean(),
                    **{"pred_"+name: (v == j).sum() if mode != "hold" else ""
                       for j, name in enumerate(WORLDS[:4])}))


def transitions(panel, d, z, data):
    v = d["verdict"]
    for first in (1, 2):
        for j in (0, 1):
            w = first*2+j
            for k, mode in enumerate(MODES):
                if mode == "hold":
                    continue
                good = z["stages"][:, first-1, j, :, k]
                a, b = v[:, w, :, k], v[:, w+6, :, k]
                success = z["success"][:, first-1, j, k]
                assert np.array_equal(success, np.all(good, axis=1))
                data["transitions.csv"].append(dict(panel=panel, first=WORLDS[first],
                    orientation="AB"[j], policy=mode, n=len(a), end_first=good[:, 0].sum(),
                    reset=good[:, 1].sum(), pair6=good[:, 2].sum(), pair7=good[:, 3].sum(),
                    pair67=np.all(good[:, 2:], axis=1).sum(), whole=success.sum(),
                    wrong4=(~good[:, 0]).sum(),
                    reset_after_wrong4=(~good[:, 0] & good[:, 1]).sum(),
                    switch6=(b[:, 6] == 3-first).sum(), exact_stay6=(a[:, 6] == first).sum(),
                    old6=(b[:, 6] == first).sum(), wrong6=(b[:, 6] != 3-first).sum(),
                    repaired7=((b[:, 6] != 3-first) & (b[:, 7] == 3-first)).sum(),
                    reverted7=((b[:, 6] == 3-first) & (b[:, 7] == first)).sum(),
                    stayed7=((a[:, 6] == first) & (a[:, 7] == first)).sum()))


def retention(panel, d, z, data):
    for e, (world, end) in enumerate([(1, 4), (3, 4), (1, 7), (3, 7), (5, 7)]):
        w = slice(2*world, 2*world+2)
        for label in ("diagnosis", "action"):
            for k, mode in enumerate(MODES):
                if mode == "hold":
                    continue
                start = z["first_"+label][:, e, :, k]
                kept = z["kept_"+label][:, e, :, k]
                valid = start >= 0
                verdict = d["verdict"][:, w, :, k]
                final = verdict[..., end]
                goal = d["fault"][:, w, end]
                assert np.all(goal == goal[0, 0])
                data["retention.csv"].append(dict(panel=panel, world=WORLDS[world], end=end,
                    first=label, policy=mode, n=start.size, eligible=valid.sum(), kept=kept.sum(),
                    rate=kept.mean(), given_first=kept.sum()/valid.sum() if valid.any() else "",
                    final_repair=(valid & ~kept & (final == goal)).sum(),
                    **{"after_"+name: ((final == c) & valid).sum()
                       for c, name in enumerate(WORLDS[:4])}))


def forks(panel, d, data):
    q = d["check"][..., 0]
    restricted = np.where(d["missing"][..., None] == np.arange(3), np.inf, d["scores"]).argmin(3)
    v = d["verdict"][..., 0]
    other = np.take_along_axis(d["fork_verdict"], restricted[..., None], axis=3)[..., 0]
    good, baseline = v == d["fault"], other == d["fault"]
    outside = q == d["missing"]
    assert np.all(other[~outside] == v[~outside])
    for w in range(12):
        for t in range(8):
            used = outside[:, w, t]
            a, b = good[:, w, t], baseline[:, w, t]
            data["forks.csv"].append(dict(panel=panel, world=WORLDS[w//2], orientation="AB"[w % 2],
                t=t, n=len(a), requested=used.sum(), full_correct=a.sum(), offered_correct=b.sum(),
                improved=(a & ~b).sum(), harmed=(~a & b).sum(),
                **{name: (used & (q[:, w, t] == c)).sum() for c, name in enumerate(CHECK)}))


def raw(panel, d, data):
    def code(x):
        return "".join(str(int(v)) for v in x)
    for i, (seed, line) in enumerate(d["seeds"]):
        for w in range(12):
            q = d["check"][i, w, :, 0]
            y = d["answer"][i, w, np.arange(8), q]
            data["tracks.csv.gz"].append(dict(panel=panel, seed=seed, line=line, world=WORLDS[w//2],
                orientation="AB"[w % 2], **{k: code(d[k][i, w]) for k in ["fault", "old", "cause",
                "cue", "sensor", "target", "loc"]}, check=code(q), bought=code(y),
                missing=code(d["missing"][i, w]), route=code(d["route"][i, w, :, 0]), action=code(d["action"][i, w, :, 0]),
                **{"verdict_"+name: code(d["verdict"][i, w, :, mode])
                   for mode, name in enumerate(MODES) if name != "hold"}))


def main(life, results, dest):
    dest.mkdir(parents=True, exist_ok=False)
    summary = json.loads((results / "summary.json").read_text())
    data = {k: [] for k in ["lines.csv", "tests.csv", "pairs.csv", "decisions.csv",
                            "transitions.csv", "retention.csv", "forks.csv", "tracks.csv.gz"]}
    for s, panel in enumerate(("test", "confirm"), 1):
        with np.load(life/(panel+".npz"), allow_pickle=False) as src:
            d = dict(src)
        with np.load(results/(panel+".npz"), allow_pickle=False) as src:
            z = dict(src)
        contrasts(panel, summary[panel], z, data)
        pairs(panel, s, d, data)
        decisions(panel, d, data)
        transitions(panel, d, z, data)
        retention(panel, d, z, data)
        forks(panel, d, data)
        raw(panel, d, data)
    for name, rows in data.items():
        save(dest / name, rows)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
