"""Prespecified held-out evaluation. All resampling units are entire histories."""

import csv
import json
from pathlib import Path
import numpy as np
from run import group_index
from sources import unpack, rng
from doubt import ACTIONS, PRICE

RESAMPLE = rng(905).integers(64, size=(5000, 64))


def ci(x, mask=None):
    v = np.asarray(x, float).reshape(64, -1)
    w = np.ones_like(v) if mask is None else np.asarray(mask, float).reshape(v.shape)
    top = (v * w).sum(1)
    bot = w.sum(1)
    if not bot.sum():
        return [None] * 3
    a = top[RESAMPLE].sum(1)
    b = bot[RESAMPLE].sum(1)
    return [
        float(top.sum() / bot.sum()),
        *np.quantile(a[b > 0] / b[b > 0], [0.025, 0.975]).tolist(),
    ]


def pair_ok(fam, a, b):
    i = np.arange(len(a))
    u = fam[i, a]
    v = fam[i, b]
    return (u > 0) & (v > 0) & (u != v)


def selected(d, key=""):
    p = d[key + "p"]
    return p[np.arange(len(p)), d[key + "count"]]


def base(d, mode):
    _, _, x, y = unpack(d, mode)
    truth = x[:, 0] == y
    i = np.arange(len(y))
    first, one, two = d["p"].T
    final = selected(d)
    count = d["count"]
    a, b = d["a"], d["b"]
    fam, _ = group_index(d, mode)
    conflict = x[i, a] != x[:, 0]
    split = pair_ok(fam, a, b)
    def risk(p):
        return (p - truth) ** 2
    forced = risk(two)
    random = np.mean((d["potential"][:, 6:] - truth[:, None]) ** 2, 1)
    fixed = {k: risk(d["potential"][i, d[k]]) for k in ("marginal", "rule", "oracle")}
    values = {
        "initial": risk(first),
        "one": risk(one),
        "forced": forced,
        "voluntary": risk(final),
        "blind_forced": risk(d["blind_p"][:, 2]),
        "blind_voluntary": risk(selected(d, "blind_")),
        "random": random,
        **fixed,
    }
    corrected = (final < 0.5) & ~truth
    spoiled = (final < 0.5) & truth
    verdict = (final >= 0.5) == truth
    total = values["voluntary"] + PRICE * count
    out = dict(
        n=len(i),
        initially_wrong=int((~truth).sum()),
        repaired=int(corrected.sum()),
        spoiled=int(spoiled.sum()),
        recovery=ci(final < 0.5, ~truth),
        damage=ci(final < 0.5, truth),
        accuracy=ci(verdict),
        forced_accuracy=ci((two >= 0.5) == truth),
        coverage=ci(np.maximum(final, 1 - final) >= 0.8),
        correct_if_confident=ci(verdict, np.maximum(final, 1 - final) >= 0.8),
        independent=ci(split),
        blind_independent=ci(pair_ok(fam, d["blind_a"], d["blind_b"])),
        voluntary_independent=ci(split, count == 2),
        first_independent=ci(fam[i, a] > 0),
        conflict_n=int(conflict.sum()),
        drop_conflict=ci(first - one, conflict),
        drop_agree=ci(first - one, ~conflict),
        conflict_continue=ci(count == 2, conflict & (count > 0)),
        agree_continue=ci(count == 2, (~conflict) & (count > 0)),
        queries=ci(count),
        count_hist=np.bincount(count, minlength=3).tolist(),
        losses={k: ci(v) for k, v in values.items()},
        total=ci(total),
        cost_delta=ci(total - risk(first)),
        brier_delta={
            k: ci(forced - values[k])
            for k in ("random", "rule", "blind_forced", "marginal")
        },
        pair_delta=ci(split.astype(float) - pair_ok(fam, d["blind_a"], d["blind_b"])),
    )
    for k in ("marginal", "rule", "oracle"):
        u, v = ACTIONS[d[k]].T
        out[k + "_independent"] = ci(pair_ok(fam, u, v))
    out["random_independent"] = ci(
        np.mean(
            [
                pair_ok(fam, np.full(len(y), u), np.full(len(y), v))
                for u, v in ACTIONS[6:]
            ],
            0,
        )
    )
    if mode == "U":
        out.pop("oracle_independent")
        out["losses"].pop("oracle")
        out["checks"] = {
            "defer": out["coverage"][0] <= 0.10,
            "brier": bool(risk(final).mean() <= 0.27),
        }
    if mode == "E":
        idx = np.repeat(d["twin"], 32, axis=0)
        altered = np.take_along_axis(fam, idx, axis=1)
        out["mirror"] = dict(
            first_changed=ci(a != d["mirror_a"]),
            pair_valid=ci(pair_ok(altered, d["mirror_a"], d["mirror_b"])),
            frozen_first_valid=ci(altered[i, a] > 0),
        )
    if mode in "ET":
        out["checks"] = dict(
            independent=out["independent"][0] >= 0.7,
            dependence_benefit=out["pair_delta"][0] >= 0.2,
            random=bool(forced.mean() <= 0.85 * random.mean()),
            rule=bool(forced.mean() <= 1.1 * values["rule"].mean()),
            recovery=out["recovery"][0] >= 0.50,
            damage=out["damage"][0] <= 0.10,
            cost=out["cost_delta"][0] < 0,
            doubt=out["drop_conflict"][0] is not None
            and out["drop_conflict"][0] >= 0.15,
        )
    if mode == "D":
        out["trajectory"] = []
        stale = risk(selected(d, "stale_"))
        for j in range(49):
            ix = np.arange(j, len(y), 49)
            out["trajectory"].append(
                dict(
                    completed=j,
                    trust=ci(first[ix]),
                    requests=ci(count[ix]),
                    brier=ci(values["voluntary"][ix]),
                    stale=ci(stale[ix]),
                )
            )
        out["fall"] = ci(first[::49] - first[24::49])
        out["rise"] = ci(first[48::49] - first[24::49])
        late = (i % 49 >= 12) & (i % 49 < 24)
        out["late"] = dict(
            live=ci(risk(final), late),
            frozen=ci(stale, late),
            delta=ci(risk(final) - stale, late),
        )
        out["checks"] = dict(
            fall=out["fall"][0] >= 0.2,
            rise=out["rise"][0] >= 0.2,
            adaptation=out["late"]["live"][0] <= 0.90 * out["late"]["frozen"][0],
        )
    out["passed"] = all(out["checks"].values())
    return out


def main():
    report = {}
    rows = []
    for rep in [1, 2]:
        for mode in "ETDU":
            with np.load(f"raw/{rep}-{mode}.npz") as f:
                d = dict(f)
            s = base(d, mode)
            report[str(rep) + mode] = s
            print(rep, mode, s["checks"], s["count_hist"])
            rows.append(
                dict(
                    rep=rep,
                    panel=mode,
                    n=s["n"],
                    independent=s["independent"][0],
                    blind=s["blind_independent"][0],
                    initial=s["losses"]["initial"][0],
                    forced=s["losses"]["forced"][0],
                    rule=s["losses"]["rule"][0],
                    random=s["losses"]["random"][0],
                    voluntary=s["losses"]["voluntary"][0],
                    total=s["total"][0],
                    repaired=s["repaired"],
                    initially_wrong=s["initially_wrong"],
                    spoiled=s["spoiled"],
                    queries=s["queries"][0],
                    accuracy=s["accuracy"][0],
                    passed=s["passed"],
                )
            )
    report["passed"] = all(x["passed"] for x in report.values())
    Path("summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    with open("panels.csv", "w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
