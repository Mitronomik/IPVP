"""Audit raw records and derive all stage tables without modifying inputs."""

import csv
import gzip
import json
import sys
from pathlib import Path
from statistics import mean
from collections import Counter
import numpy as np
from engine import MODES, Agent, Model
from study import plan, exam, evaluate, CASES


def rho(values):
    if len(set(values)) == 1:
        return None
    rank = [sum(t < x for t in values) + 0.5 * values.count(x) for x in values]
    return float(np.corrcoef(rank, range(len(rank)))[0, 1])


def ci(d):
    x = np.array(d)
    m = np.random.default_rng(904).choice(x, (5000, len(d))).mean(1)
    return [mean(d), *np.percentile(m, [2.5, 97.5]).tolist()]


def audit(stage, folder):
    rows = [json.loads(line) for line in gzip.open(folder / f"{stage}.jsonl.gz")]
    assert Counter(
        (r["stage"], r["case"], r["seed"], r["mode"]) for r in rows
    ) == Counter((*t, m) for t in plan(stage) for m in MODES)
    groups = {}
    for r in rows:
        t = r["trace"]
        key = (r["case"], r["seed"])
        assert len(t) == (18 if stage == "C" else 30)
        sig = [b["experience"] for b in t]
        assert groups.setdefault(key, sig) == sig
        assert all(
            0 < b["mac"] <= 500000 and b["params"] <= 512 and b["replay"] <= 128
            for b in t
        )
        a = Agent.restore(r["final"])
        assert a.state() == r["final"] and a.model.serial() == r["checkpoints"][-1]
        assert len(r["checkpoints"]) == len(t) // 6
        for b, s in zip(t[5::6], r["checkpoints"]):
            m = Model.load(s)
            assert m.params == b["params"]
            check = evaluate(m, exam(r["seed"], b["block"], b["level"], r["case"]))
            for k, v in check.items():
                assert abs(v - b["exam"][str(b["level"])][k]) < 1e-10
    return rows


def metrics(r):
    t = r["trace"]
    ends = t[5::6]
    c = r["stage"] == "C"
    mid = ends[1:2] if c else ends[1:]

    def current(b):
        return b["exam"][str(b["level"])]

    def learned(b):
        pen = t[b["block"] - 1]["exam"]
        return {k for k, d in b["exam"].items() if max(d["mse"], pen[k]["mse"]) <= 0.02}

    good = [learned(b) for b in ends]
    retained = len(good[-1])
    cost = sum(b["mac"] for b in t)
    grow = [b for b in t if b["delta"] > 0]
    useful = [b for b in grow if b["pair"][1] <= 0.98 * b["pair"][0]]

    def inside(seq):
        return sum(6 <= b["block"] < (12 if c else 30) for b in seq)

    return dict(
        stage=r["stage"],
        case=r["case"],
        seed=r["seed"],
        mode=r["mode"],
        mse=mean(current(b)["mse"] for b in mid),
        effect=mean(current(b)["effect"] for b in mid),
        sign=mean(current(b)["direction"] for b in mid),
        dominant=mean(current(b)["dominant"] for b in mid),
        transfer=None if c else mean(b["transfer"]["mse"] for b in mid),
        old=ends[-1]["exam"]["0"]["mse"],
        first=ends[0]["exam"]["0"]["mse"],
        mastered=len(set.union(*good)),
        retained=retained,
        prior_retained=len(set.union(*good[:-1]) & good[-1]),
        mac=cost,
        per_law=cost / retained if retained else None,
        selection=sum(b["selection"] for b in t),
        policy=sum(b["policy_cost"] for b in t),
        probes=sum(b["query_cost"] for b in t),
        growth=len(grow),
        useful=len(useful),
        inside=inside(grow),
        benefit=inside(useful),
        shrink=sum(b["delta"] < 0 for b in t),
        rho=None if c else rho([b["params"] for b in ends]),
        **{
            k: t[-1][k]
            for k in [
                "units",
                "links",
                "params",
                "depth",
                "modules",
                "kinds",
                "replay",
                "policy_weights",
            ]
        },
    )


def write(name, rows):
    with open(name, "w") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def summarize(rows, case):
    s = [r for r in rows if r["case"] == case]
    modes = {
        m: sorted([metrics(r) for r in s if r["mode"] == m], key=lambda x: x["seed"])
        for m in MODES
    }
    costs = [mean(x["mac"] for x in rr) for rr in modes.values()]
    d = dict(cost_gap=max(costs) / min(costs) - 1, models={}, comparisons={})
    for mode, rr in modes.items():
        stats = {}
        for k in list(rr[0])[4:]:
            a = [r[k] for r in rr if r[k] is not None]
            stats[k] = mean(a) if a else None
        stats.update(
            seeds_growth=sum(x["inside"] > 0 for x in rr),
            seeds_useful=sum(x["benefit"] > 0 for x in rr),
            rho_defined=sum(x["rho"] is not None for x in rr),
        )
        d["models"][mode] = stats
        if mode != "learned":
            pairs = list(zip(modes["learned"], rr))
            d["comparisons"][mode] = dict(
                passed=sum(
                    a["mse"] <= 0.95 * b["mse"]
                    or (a["mse"] <= 1.02 * b["mse"] and a["mac"] <= 0.9 * b["mac"])
                    for a, b in pairs
                ),
                delta_ci=ci([a["mse"] - b["mse"] for a, b in pairs]),
            )
    ll = [r for r in s if r["mode"] == "learned"]
    for k in ("offered", "accepted"):
        d[k] = dict(
            Counter(
                b["action"]
                for r in ll
                for b in r["trace"]
                if k == "offered" or b["accepted"]
            )
        )
    if case in CASES:
        d["passed"] = (
            d["models"]["learned"]["seeds_growth"] >= (6)
            if case == "switch"
            else d["models"]["learned"]["seeds_growth"] <= 2
        )
    else:
        d["joint"] = sum(
            a["benefit"] >= 1
            and a["retained"] >= 2
            and a["old"] <= 0.02
            and all(a[k] <= 1.05 * b[k] for k in ["effect", "transfer"])
            for a, b in zip(modes["learned"], modes["fixed12"])
        )
        d["passed"] = d["joint"] >= 6 and all(
            q["passed"] >= 7 for q in d["comparisons"].values()
        )
    d["passed"] = d["passed"] and d["cost_gap"] <= 0.05
    return d


def main(folder):
    allruns = []
    levels = []
    result = {}
    for stage in "CMAR":
        rows = audit(stage, folder)
        allruns.extend(map(metrics, rows))
        result[stage] = {
            case: summarize(rows, case) for case in sorted({r["case"] for r in rows})
        }
        for r in rows:
            for b in r["trace"][5::6]:
                levels.append(
                    dict(
                        stage=stage,
                        case=r["case"],
                        seed=r["seed"],
                        mode=r["mode"],
                        block=b["block"],
                        level=b["level"],
                        **b["exam"][str(b["level"])],
                        old=b["exam"]["0"]["mse"],
                        transfer=b.get("transfer", {}).get("mse"),
                        **{
                            k: b[k]
                            for k in [
                                "units",
                                "links",
                                "params",
                                "depth",
                                "modules",
                                "kinds",
                                "replay",
                            ]
                        },
                    )
                )
    result["decision"] = all(
        result[k][c]["passed"]
        for k, c in [("C", w) for w in CASES] + [("M", "M"), ("R", "M")]
    )
    result["active_minus_passive"] = {}
    for tag, stages in [("initial", ["M", "A"]), ("replica", ["R"])]:
        active = {
            w: {
                r["seed"]: r["mse"]
                for r in allruns
                if r["stage"] in stages and r["case"] == w and r["mode"] == "learned"
            }
            for w in ["M", "A"]
        }
        result["active_minus_passive"][tag] = ci(
            [v - active["M"][s] for s, v in active["A"].items()]
        )
    write("runs.csv", allruns)
    write("levels.csv", levels)
    Path("summary.json").write_text(
        json.dumps(result, allow_nan=False, indent=2) + "\n"
    )
    print(len(allruns), "runs,", len(levels), "checkpoints. PASS =", result["decision"])


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("."))
